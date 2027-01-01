#include "lanes.h"
#include "attention.h"

// What the kernels of a prompt chunk's attention on the matrix units share
// (attention/attend_tensor, attention/attend_int8; Engine/AttentionTensor.swift).

typedef matmul2d<matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroup> AttendOp;     // as LaneOp, its right operand [k][output]
typedef decltype(metal::declval<thread AttendOp &>().template get_left_input_cooperative_tensor<half, half, float>()) AttendRows;
typedef decltype(metal::declval<thread AttendOp &>().template get_right_input_cooperative_tensor<half, half, float>()) AttendValues;
typedef decltype(metal::declval<thread AttendOp &>()
                     .template get_destination_cooperative_tensor<AttendRows, AttendValues, float>()) AttendAcc;

constant constexpr uint kAttendRows = 32;     // rows of a tile (Ops.attendRows)
constant constexpr uint kAttendBlock = 4;     // keys per block (Ops.attendBlock)

struct AttendParams {
    uint tokens;
    uint heads;
    uint kvHeads;
    uint headDim;
    uint startPos;       // position of token 0
    uint hasIndexer;     // 0: every earlier position; 1: `lists`
    uint groups;         // row width of `selected`
    uint tileTokens;     // at most 8 with an indexer
    uint listStride;     // uints per tile's list
    uint window;         // 0: none
    uint sinks;
    float scale;
    uint halves;         // attend_int8: 1: the output as halves
};
