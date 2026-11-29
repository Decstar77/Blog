#pragma once

#include "core/rt_defs.h"

#include <cstdint>

/*
===============================================================================
Deterministic lockstep command definitions
===============================================================================
*/
enum CmdType : uint8_t {
    Cmd_None = 0,
    Cmd_Move,
    Cmd_AttackMove,
    Cmd_AttackTarget,
    Cmd_Patrol,
    Cmd_HoldPosition,
    Cmd_Stop,
    Cmd_Harvest,
    Cmd_Build,
    Cmd_Train,
    Cmd_CancelTrain,
    Cmd_SetRally,
};

enum CmdFlags : uint8_t {
    CMD_FLAG_NONE = 0,
    CMD_FLAG_QUEUE = 1 << 0, // Shift-queued order
};

constexpr uint16_t MAX_CMD_ENTITIES = 128;
constexpr uint16_t MAX_CMDS_PER_TURN = 8;

struct SimCommand {
    CmdType     type;
    uint8_t     playerId;
    uint8_t     flags;
    uint8_t     param;              // EntityKind for Build/Train, slot index for CancelTrain
    int32_t     targetX;            // Fixed.raw world X, or build-tile X for Cmd_Build
    int32_t     targetY;            // Fixed.raw world Y, or build-tile Y for Cmd_Build
    EntityId    targetEntity;       // AttackTarget, Harvest (Refinery), or Build repair/resume
    uint16_t    targetResourceIdx;  // Harvest (Mineral/Geyser), RESOURCE_IDX_INVALID if none
    uint16_t    entityCount;
    EntityId    entities[MAX_CMD_ENTITIES];
};
