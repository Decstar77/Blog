#pragma once

#include "core/rt_defs.h"
#include "sim/rt_map.h"

#include <cstdint>
#include <string>

/*
===============================================================================
JSON-Serializable Map Asset (shared by RTSEditor, RTSGame, and RTSGameTests)
===============================================================================
*/
constexpr int32_t MAP_FORMAT_VERSION = 1;
constexpr int32_t MAX_MAP_UNITS = 128;

struct MapResourceDef {
    ResourceKind kind;
    int32_t      buildX;
    int32_t      buildY;
    int32_t      amount;
};

struct MapStartDef {
    uint8_t player;
    int32_t buildX;
    int32_t buildY;
};

struct MapUnitDef {
    EntityKind kind;
    uint8_t    player;
    int32_t    buildX;
    int32_t    buildY;
};

struct MapAsset {
    int32_t        version;
    char           name[64];
    char           author[64];
    char           tileset[64];
    int32_t        width;
    int32_t        height;

    TileTerrain    terrain[MAP_BUILD_W * MAP_BUILD_H];
    uint8_t        variant[MAP_BUILD_W * MAP_BUILD_H];

    MapStartDef    starts[MAX_PLAYERS];
    uint8_t        startCount;

    MapResourceDef resources[MAX_RESOURCES];
    uint16_t       resourceCount;

    MapUnitDef     units[MAX_MAP_UNITS];
    uint16_t       unitCount;
};

void        map_asset_init_empty( MapAsset & asset, const char * name = "Untitled Map", TileTerrain fill = Terrain_Grass );
void        map_asset_make_default_skirmish_2p( MapAsset & asset, uint32_t variantSeed = 101u );
void        map_asset_make_test_map( MapAsset & asset, uint32_t variantSeed = 202u );
void        map_asset_apply_to_sim_map( const MapAsset & asset, SimMap & outMap );
uint32_t    map_asset_compute_hash( const MapAsset & asset );
bool        map_asset_validate( const MapAsset & asset, std::string * outError = nullptr );

bool        map_asset_save_json( const MapAsset & asset, const char * filePath, std::string * outError = nullptr );
bool        map_asset_load_json( const char * filePath, MapAsset & outAsset, std::string * outError = nullptr );
