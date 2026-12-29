import Metal

/// Overlapping kernel launches. A serial encoder drains the GPU between any
/// two dispatches, needed or not; for a decode step's hundreds of small
/// kernels that wait is a large part of the time (Qwen4 int4-linears on M5
/// Max: 985 dispatches, 11.5 ms against 6.4 with no waits at all). A
/// concurrent encoder waits only at barriers. Engine code launches through
/// `launchThreadgroups` / `launchThreads`, which put a barrier before every
/// dispatch of a concurrent encoder, so order is kept unless code says that
/// launches are independent (`launchLanes`). On a serial encoder they are
/// plain dispatches. Raw `dispatch...` calls would skip the barrier
/// (OverlapTests checks the engine has none).
enum Overlap {
    /// The stage being encoded, whose launches share one barrier. Used by
    /// the thread encoding it only.
    final class Stage: @unchecked Sendable {
        /// Launches of the current step.
        var launches = 0
    }
    @TaskLocal static var stage: Stage? = nil
}

/// Work that encodes at most one launch.
typealias LaunchStep = () throws -> Void

extension MTLComputeCommandEncoder {
    /// Waits for every launch so far (concurrent encoders; within a stage
    /// the stage's own barrier did).
    private func orderLaunch() {
        if let s = Overlap.stage {
            s.launches += 1
            precondition(s.launches == 1, "a lane step may launch one kernel only: the second would not wait for the first")
        } else if dispatchType == .concurrent {
            memoryBarrier(scope: .buffers)
        }
    }

    func launchThreadgroups(_ groups: MTLSize, threadsPerThreadgroup t: MTLSize) {
        orderLaunch()
        dispatchThreadgroups(groups, threadsPerThreadgroup: t)
    }

    /// A launch that the next one of the same lane step reads. Only chunks
    /// have such steps: on a serial encoder every launch waits for the one before.
    func launchFirst(_ groups: MTLSize, threadsPerThreadgroup t: MTLSize) {
        if Overlap.stage != nil {
            precondition(dispatchType == .serial, "a lane step may launch one kernel only: the second would not wait for the first")
        } else {
            orderLaunch()
        }
        dispatchThreadgroups(groups, threadsPerThreadgroup: t)
    }

    func launchThreads(_ threads: MTLSize, threadsPerThreadgroup t: MTLSize) {
        orderLaunch()
        dispatchThreads(threads, threadsPerThreadgroup: t)
    }

    /// Indirect launches (batched experts) belong to chunks, which run on
    /// serial encoders: a barrier is not known to cover the arguments.
    func launchThreadgroups(indirectBuffer b: MTLBuffer, indirectBufferOffset o: Int, threadsPerThreadgroup t: MTLSize) {
        precondition(dispatchType == .serial, "indirect launches need a serial encoder")
        orderLaunch()
        dispatchThreadgroups(indirectBuffer: b, indirectBufferOffset: o, threadsPerThreadgroup: t)
    }

    /// Runs independent chains of launches side by side. Steps of one lane
    /// keep their order; no lane may read or write what another writes.
    /// Lanes end together: the last stage holds every lane's last step, the
    /// one before it their second to last, ... and each stage waits for the
    /// one before.
    /// The same launches as lane after lane, so the same bits.
    func launchLanes(_ lanes: [LaunchStep]...) throws { try launchLanes(lanes) }

    func launchLanes(_ lanes: [[LaunchStep]]) throws {
        precondition(Overlap.stage == nil, "nested lanes")
        let stages = lanes.map(\.count).max() ?? 0
        for i in 0..<stages {
            if dispatchType == .concurrent { memoryBarrier(scope: .buffers) }
            let stage = Overlap.Stage()
            try Overlap.$stage.withValue(stage) {
                for lane in lanes where i >= stages - lane.count {
                    stage.launches = 0
                    try lane[i - (stages - lane.count)]()
                }
            }
        }
    }
}

extension Model {
    /// The encoder of a step whose sessions run at most `tokens` tokens
    /// each: overlapping (`performance.overlappingLaunches`) for decode-sized
    /// steps; chunks, whose kernels are long (and may launch twice in a lane's
    /// step: `launchFirst`), stay serial.
    func stepEncoder(_ cmd: MTLCommandBuffer, tokens: Int) -> MTLComputeCommandEncoder? {
        let decode = ops.linearClass(rows: tokens) == .perRow && tokens < (moe?.batchMinTokens ?? .max)
        return cmd.makeComputeCommandEncoder(dispatchType: overlappingLaunches && decode ? .concurrent : .serial)
    }
}
