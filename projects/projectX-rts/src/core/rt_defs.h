#pragma once

#include <cstdint>

/*
===============================================================================
Core simulation, map, and presentation constants
===============================================================================
*/
constexpr int32_t SIM_TICK_RATE = 20;           // 20 Hz simulation (50 ms per tick)
constexpr int32_t SIM_TICK_MS = 1000 / SIM_TICK_RATE;
constexpr int32_t TICKS_PER_TURN = 2;           // 100 ms lockstep turn
constexpr int32_t DEFAULT_TURN_DELAY = 2;       // 200 ms command latency

constexpr int32_t VIRTUAL_W = 640;
constexpr int32_t VIRTUAL_H = 360;
constexpr int32_t HUD_H = 92;
constexpr int32_t VIEWPORT_H = VIRTUAL_H - HUD_H;

constexpr int32_t BUILD_TILE_PX = 32;
constexpr int32_t WALK_TILE_PX = 16;
constexpr int32_t WALK_PER_BUILD = BUILD_TILE_PX / WALK_TILE_PX; // 2

constexpr int32_t MAP_BUILD_W = 64;
constexpr int32_t MAP_BUILD_H = 64;
constexpr int32_t MAP_WALK_W = MAP_BUILD_W * WALK_PER_BUILD;     // 128
constexpr int32_t MAP_WALK_H = MAP_BUILD_H * WALK_PER_BUILD;     // 128
constexpr int32_t MAP_WORLD_W = MAP_BUILD_W * BUILD_TILE_PX;     // 2048
constexpr int32_t MAP_WORLD_H = MAP_BUILD_H * BUILD_TILE_PX;     // 2048

constexpr int32_t MAX_PLAYERS = 4;
constexpr int32_t MAX_ENTITIES = 1024;
constexpr int32_t MAX_PROJECTILES = 512;
constexpr int32_t MAX_RESOURCES = 128;
constexpr int32_t MAX_ORDER_QUEUE = 8;
constexpr int32_t MAX_TRAIN_QUEUE = 5;
constexpr int32_t MAX_SUPPLY_CAP = 200;

constexpr uint16_t RESOURCE_IDX_INVALID = 0xFFFFu;
constexpr uint8_t PLAYER_NEUTRAL = 0xFFu;

enum ResourceKind : uint8_t {
    Resource_Mineral = 0,
    Resource_Geyser,
};

/*
===============================================================================
Generational entity handle (gen == 0 is always invalid)
===============================================================================
*/
struct EntityId {
    uint16_t index;
    uint16_t gen;

    constexpr bool valid() const { return gen != 0; }
    constexpr bool operator==( EntityId o ) const { return index == o.index && gen == o.gen; }
    constexpr bool operator!=( EntityId o ) const { return !( *this == o ); }
};

constexpr EntityId ENTITY_ID_INVALID = { 0, 0 };

/*
===============================================================================
Entity kinds & static data-driven definitions
===============================================================================
*/
enum EntityKind : uint8_t {
    Entity_None = 0,

    // Units
    Entity_Worker,
    Entity_Marine,
    Entity_Tank,

    // Buildings
    Entity_CommandCenter,
    Entity_SupplyDepot,
    Entity_Refinery,
    Entity_Barracks,
    Entity_Factory,

    Entity_KindCount
};

struct EntityDef {
    EntityKind  kind;
    const char * name;
    const char * shortName;
    char        hotkey;
    bool        isBuilding;
    bool        requiresGeyser;
    bool        isDropOff;
    int32_t     maxHp;
    int32_t     armor;
    int32_t     mineralCost;
    int32_t     gasCost;
    int32_t     supplyCost;
    int32_t     supplyProvided;
    int32_t     buildTicks;          // construction ticks (building) or train ticks (unit)
    int32_t     radiusPx;            // unit collision radius (px)
    uint8_t     clearanceNeeded;     // walk-tile clearance needed (1=small, 2=large)
    uint8_t     tileW;               // build tiles wide (buildings)
    uint8_t     tileH;               // build tiles tall (buildings)
    int32_t     speedPxPerSec;       // unit movement speed
    int32_t     attackDamage;
    int32_t     attackRangePx;
    int32_t     acquireRangePx;
    int32_t     attackCooldownTicks;
    int32_t     projectileSpeedPx;   // 0 = instant melee
    EntityKind  prerequisite;
    EntityKind  trainedAt;
};

constexpr EntityDef ENTITY_DEFS[Entity_KindCount] = {
    // Entity_None
    { Entity_None, "None", "", 0, false, false, false, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, Entity_None, Entity_None },

    // Entity_Worker (SCV-inspired)
    { Entity_Worker, "SCV Worker", "SCV", 'W', false, false, false,
      60, 0, 50, 0, 1, 0, 160, // 8s train
      6, 1, 0, 0, 78,
      5, 18, 96, 16, 0,
      Entity_None, Entity_CommandCenter },

    // Entity_Marine (Ranged infantry)
    { Entity_Marine, "Marine", "MRN", 'M', false, false, false,
      45, 0, 50, 0, 1, 0, 200, // 10s train
      6, 1, 0, 0, 88,
      6, 132, 180, 13, 420,
      Entity_None, Entity_Barracks },

    // Entity_Tank (Heavy armored ranged)
    { Entity_Tank, "Heavy Tank", "TNK", 'T', false, false, false,
      160, 2, 150, 100, 2, 0, 340, // 17s train
      11, 2, 0, 0, 58,
      30, 196, 232, 34, 340,
      Entity_None, Entity_Factory },

    // Entity_CommandCenter
    { Entity_CommandCenter, "Command Center", "CC", 'C', true, false, true,
      1500, 1, 400, 0, 0, 10, 500, // 25s build
      44, 1, 4, 3, 0,
      0, 0, 0, 0, 0,
      Entity_None, Entity_None },

    // Entity_SupplyDepot
    { Entity_SupplyDepot, "Supply Depot", "SUP", 'S', true, false, false,
      500, 1, 100, 0, 0, 8, 220, // 11s build
      28, 1, 3, 2, 0,
      0, 0, 0, 0, 0,
      Entity_None, Entity_None },

    // Entity_Refinery
    { Entity_Refinery, "Refinery", "REF", 'R', true, true, false,
      750, 1, 100, 0, 0, 0, 240, // 12s build
      32, 1, 4, 2, 0,
      0, 0, 0, 0, 0,
      Entity_None, Entity_None },

    // Entity_Barracks
    { Entity_Barracks, "Barracks", "RAX", 'B', true, false, false,
      1000, 1, 150, 0, 0, 0, 320, // 16s build
      44, 1, 4, 3, 0,
      0, 0, 0, 0, 0,
      Entity_CommandCenter, Entity_None },

    // Entity_Factory
    { Entity_Factory, "Factory", "FAC", 'F', true, false, false,
      1250, 1, 150, 100, 0, 0, 380, // 19s build
      44, 1, 4, 3, 0,
      0, 0, 0, 0, 0,
      Entity_Barracks, Entity_None },
};

inline const EntityDef & entity_def( EntityKind kind ) {
    if ( kind >= Entity_KindCount ) {
        return ENTITY_DEFS[Entity_None];
    }
    return ENTITY_DEFS[kind];
}

inline bool entity_kind_is_unit( EntityKind kind ) {
    return kind > Entity_None && kind < Entity_KindCount && !ENTITY_DEFS[kind].isBuilding;
}

inline bool entity_kind_is_building( EntityKind kind ) {
    return kind > Entity_None && kind < Entity_KindCount && ENTITY_DEFS[kind].isBuilding;
}
