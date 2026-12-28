import Foundation
import Testing
@testable import MetalChicken

@Suite struct DiskSpaceTests {
    @Test func zeroImportantCapacityIsNotAFullDisk() {
        #expect(DiskSpace.larger(important: 0, plain: 500) == 500)
        #expect(DiskSpace.larger(important: 700, plain: 500) == 700)
        #expect(DiskSpace.larger(important: nil, plain: 500) == 500)
        #expect(DiskSpace.larger(important: 0, plain: 0) == 0)
        #expect(DiskSpace.larger(important: nil, plain: nil) == nil)
    }

    @Test func readsTheVolume() throws {
        let url = FileManager.default.temporaryDirectory
        let plain = try #require(try url.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity)
        // Other processes may write between the two reads.
        #expect(try #require(DiskSpace.free(at: url)) > Int64(plain) / 2)
    }
}
