#pragma once

#include "core/rt_defs.h"
#include "core/rt_fixed.h"
#include "core/rt_memory.h"
#include "sim/rt_cmd.h"
#include "sim/rt_map.h"
#include "sim/rt_map_io.h"
#include "sim/rt_path.h"

#include <cstdint>

/*
===============================================================================
Deterministic RTS Simulation State
===============================================================================
*/
struct ResourceNode {
    bool            active;
    ResourceKind    kind;
    int32_t         buildX;
    int32_t         buildY;
    uint8_t         tileW;
    uint8_t         tileH;
    FixVec2         pos;
    int32_t         amount;
    EntityId        refineryId;
    EntityId        harvesterId;
};

enum OrderType : uint8_t {
    Order_None = 0,
    Order_Move,
    Order_AttackMove,
    Order_AttackTarget,
    Order_Patrol,
    Order_HoldPosition,
    Order_HarvestMove,
    Order_HarvestMine,
    Order_HarvestReturn,
    Order_BuildMove,
    Order_BuildConstruct,
};

struct UnitOrder {
    OrderType   type;
    FixVec2     targetPos;
    FixVec2     patrolOrigin;
    EntityId    targetEntity;
    uint16_t    targetResourceIdx;
    EntityKind  buildKind;
    int32_t     buildTileX;
    int32_t     buildTileY;
    uint32_t    groupMoveId;
    bool        patrolReturning;
};

struct Entity {
    bool        alive;
    uint16_t    gen;
    EntityKind  kind;
    uint8_t     owner;

    FixVec2     pos;
    FixVec2     prevPos;
    FixVec2     vel;
    FixVec2     yieldVel;
    uint8_t     facing;

    int32_t     hp;

    // Building state
    int32_t     buildX;
    int32_t     buildY;
    bool        underConstruction;
    int32_t     buildProgressTicks;
    uint16_t    geyserResourceIdx;
    EntityKind  trainQueue[MAX_TRAIN_QUEUE];
    uint8_t     trainCount;
    int32_t     trainProgressTicks;
    FixVec2     rallyPos;
    uint16_t    rallyResourceIdx;
    EntityId    rallyEntity;

    // Unit state
    UnitOrder   orders[MAX_ORDER_QUEUE];
    uint8_t     orderCount;

    int8_t      flowSlot;
    uint32_t    flowObstacleVer;
    UnitPath    path;
    uint16_t    repathCooldown;
    uint16_t    stuckTicks;
    uint32_t    arrivedGroupId;
    uint16_t    arrivedHoldTicks;

    int32_t     attackCooldown;
    int32_t     muzzleFlashTicks;

    uint8_t     cargoKind; // 0=none, 1=mineral, 2=gas
    uint8_t     cargoAmount;
    int32_t     harvestTimer;
    uint16_t    lastResourceIdx;
    EntityId    lastRefineryId;
};

struct Projectile {
    bool        active;
    uint8_t     owner;
    EntityKind  sourceKind;
    FixVec2     pos;
    FixVec2     prevPos;
    FixVec2     targetPos;
    EntityId    targetEntity;
    int32_t     damage;
    int32_t     speedPxPerSec;
};

struct PlayerState {
    bool        active;
    bool        defeated;
    int32_t     minerals;
    int32_t     gas;
    int32_t     supplyUsed;
    int32_t     supplyCap;
    FixVec2     startPos;
};

enum SimEventKind : uint8_t {
    SimEvent_None = 0,
    SimEvent_HitSpark,
    SimEvent_Explosion,
    SimEvent_BuildComplete,
    SimEvent_UnitTrained,
};

struct SimEvent {
    SimEventKind kind;
    uint8_t      owner;
    FixVec2      pos;
    uint32_t     tick;
};

constexpr int32_t MAX_SIM_EVENTS = 64;

struct SimState {
    SimMap          map;
    FlowFieldCache  pathCache;
    SimRng          rng;

    uint32_t        tick;
    uint32_t        nextGroupMoveId;
    uint32_t        lastStateHash;
    uint8_t         playerCount;
    int8_t          winnerPlayer; // -1 = ongoing, 0..3 = winner, -2 = draw

    PlayerState     players[MAX_PLAYERS];
    Entity          entities[MAX_ENTITIES];
    Projectile      projectiles[MAX_PROJECTILES];
    ResourceNode    resources[MAX_RESOURCES];
    uint16_t        resourceCount;

    // Ring buffer of visual events (excluded from deterministic hash)
    SimEvent        events[MAX_SIM_EVENTS];
    uint32_t        eventWriteIdx;
};

SimState *  sim_create( Arena & permArena );
void        sim_init_skirmish( SimState & sim, uint32_t seed, uint8_t playerCount );
void        sim_init_from_map( SimState & sim, const MapAsset & asset, uint32_t seed, uint8_t playerCount );
void        sim_step( SimState & sim, Arena & scratch, const SimCommand * cmds, int32_t cmdCount );
uint32_t    sim_compute_hash( const SimState & sim );

Entity *        sim_get_entity( SimState & sim, EntityId id );
const Entity *  sim_get_entity( const SimState & sim, EntityId id );
EntityId        sim_entity_id( const SimState & sim, int32_t index );
EntityId        sim_spawn_unit( SimState & sim, EntityKind kind, uint8_t owner, FixVec2 pos );
EntityId        sim_spawn_building( SimState & sim, EntityKind kind, uint8_t owner, int32_t bx, int32_t by, bool underConstruction, uint16_t geyserIdx = RESOURCE_IDX_INVALID );

bool        sim_has_prerequisite( const SimState & sim, uint8_t playerId, EntityKind kind );
bool        sim_can_place_building( const SimState & sim, uint8_t playerId, EntityKind kind, int32_t bx, int32_t by, uint16_t * outGeyserIdx = nullptr );
int32_t     sim_find_geyser_at( const SimState & sim, int32_t bx, int32_t by );
