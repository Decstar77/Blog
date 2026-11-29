#include "sim/rt_map_io.h"
#include "core/rt_fixed.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

/*
==========================
==========================
*/
static void copy_str( char * dst, size_t dstSize, const char * src ) {
    if ( dstSize == 0 ) {
        return;
    }
    if ( !src ) {
        dst[0] = '\0';
        return;
    }
    snprintf( dst, dstSize, "%s", src );
}

static char terrain_to_char( TileTerrain t ) {
    switch ( t ) {
        case Terrain_Dirt:  return 'D';
        case Terrain_Metal: return 'M';
        case Terrain_Cliff: return 'C';
        case Terrain_Grass:
        default:            return 'G';
    }
}

static TileTerrain char_to_terrain( char c ) {
    switch ( c ) {
        case 'D': case 'd': return Terrain_Dirt;
        case 'M': case 'm': return Terrain_Metal;
        case 'C': case 'c': return Terrain_Cliff;
        case 'G': case 'g':
        default:            return Terrain_Grass;
    }
}

static uint32_t fnv1a_bytes( uint32_t hash, const void * data, size_t len ) {
    const uint8_t * bytes = (const uint8_t *) data;
    for ( size_t i = 0; i < len; ++i ) {
        hash ^= (uint32_t) bytes[i];
        hash *= 16777619u;
    }
    return hash;
}

/*
==========================
==========================
*/
void map_asset_init_empty( MapAsset & asset, const char * name, TileTerrain fill ) {
    memset( &asset, 0, sizeof( MapAsset ) );
    asset.version = MAP_FORMAT_VERSION;
    copy_str( asset.name, sizeof( asset.name ), name ? name : "Untitled Map" );
    copy_str( asset.author, sizeof( asset.author ), "ProjectX" );
    copy_str( asset.tileset, sizeof( asset.tileset ), "default" );
    asset.width = MAP_BUILD_W;
    asset.height = MAP_BUILD_H;

    SimRng rng = {};
    sim_rng_seed( rng, 1337u );

    for ( int32_t by = 0; by < MAP_BUILD_H; ++by ) {
        for ( int32_t bx = 0; bx < MAP_BUILD_W; ++bx ) {
            int32_t idx = map_build_idx( bx, by );
            bool border = ( bx == 0 || by == 0 || bx == MAP_BUILD_W - 1 || by == MAP_BUILD_H - 1 );
            asset.terrain[idx] = border ? Terrain_Cliff : fill;
            asset.variant[idx] = (uint8_t) ( sim_rng_next( rng ) & 3u );
        }
    }
}

/*
==========================
Populate MapAsset with the built-in 2P symmetrical skirmish layout
==========================
*/
void map_asset_make_default_skirmish_2p( MapAsset & asset, uint32_t variantSeed ) {
    memset( &asset, 0, sizeof( MapAsset ) );
    asset.version = MAP_FORMAT_VERSION;
    copy_str( asset.name, sizeof( asset.name ), "Skirmish 2P" );
    copy_str( asset.author, sizeof( asset.author ), "ProjectX" );
    copy_str( asset.tileset, sizeof( asset.tileset ), "default" );
    asset.width = MAP_BUILD_W;
    asset.height = MAP_BUILD_H;

    SimMap tmpMap = {};
    SimRng rng = {};
    sim_rng_seed( rng, variantSeed );
    map_init_skirmish_2p( tmpMap, rng );

    memcpy( asset.terrain, tmpMap.buildTerrain, sizeof( asset.terrain ) );
    memcpy( asset.variant, tmpMap.buildVariant, sizeof( asset.variant ) );

    asset.startCount = 2;
    asset.starts[0] = { 0, 9, 9 };
    asset.starts[1] = { 1, MAP_BUILD_W - 13, MAP_BUILD_H - 12 };

    const int32_t mCoords[8][2] = {
        { 4, 7 }, { 4, 9 }, { 4, 11 }, { 4, 13 },
        { 6, 5 }, { 8, 5 }, { 10, 5 }, { 12, 5 },
    };
    const int32_t natCoords[6][2] = {
        { 25, 3 }, { 27, 3 }, { 29, 3 }, { 31, 3 }, { 33, 4 }, { 33, 6 }
    };

    auto pushRes = [&]( ResourceKind kind, int32_t bx, int32_t by, int32_t amt ) {
        if ( asset.resourceCount < MAX_RESOURCES ) {
            asset.resources[asset.resourceCount++] = { kind, bx, by, amt };
        }
    };

    // Player 1 main + natural
    for ( int32_t i = 0; i < 8; ++i ) {
        pushRes( Resource_Mineral, mCoords[i][0], mCoords[i][1], 1500 );
    }
    pushRes( Resource_Geyser, 15, 6, 2500 );
    for ( int32_t i = 0; i < 6; ++i ) {
        pushRes( Resource_Mineral, natCoords[i][0], natCoords[i][1], 1500 );
    }
    pushRes( Resource_Geyser, 24, 6, 2500 );

    // Mirrored Player 2 main + natural
    for ( int32_t i = 0; i < 8; ++i ) {
        pushRes( Resource_Mineral, MAP_BUILD_W - 2 - mCoords[i][0], MAP_BUILD_H - 1 - mCoords[i][1], 1500 );
    }
    pushRes( Resource_Geyser, MAP_BUILD_W - 4 - 15, MAP_BUILD_H - 2 - 6, 2500 );
    for ( int32_t i = 0; i < 6; ++i ) {
        pushRes( Resource_Mineral, MAP_BUILD_W - 2 - natCoords[i][0], MAP_BUILD_H - 1 - natCoords[i][1], 1500 );
    }
    pushRes( Resource_Geyser, MAP_BUILD_W - 4 - 24, MAP_BUILD_H - 2 - 6, 2500 );
}

/*
==========================
==========================
*/
void map_asset_apply_to_sim_map( const MapAsset & asset, SimMap & outMap ) {
    memset( &outMap, 0, sizeof( SimMap ) );
    for ( int32_t by = 0; by < MAP_BUILD_H; ++by ) {
        for ( int32_t bx = 0; bx < MAP_BUILD_W; ++bx ) {
            int32_t idx = map_build_idx( bx, by );
            map_set_build_tile( outMap, bx, by, asset.terrain[idx] );
            outMap.buildVariant[idx] = asset.variant[idx] & 3u;
        }
    }
    outMap.obstacleVersion = 1;
    map_recompute_clearance( outMap );
}

/*
==========================
Deterministic canonical FNV-1a hash of map layout (for lobby checksums)
==========================
*/
uint32_t map_asset_compute_hash( const MapAsset & asset ) {
    uint32_t h = 2166136261u;
    h = fnv1a_bytes( h, &asset.width, sizeof( asset.width ) );
    h = fnv1a_bytes( h, &asset.height, sizeof( asset.height ) );
    h = fnv1a_bytes( h, asset.terrain, sizeof( asset.terrain ) );
    h = fnv1a_bytes( h, &asset.startCount, sizeof( asset.startCount ) );
    for ( uint8_t i = 0; i < asset.startCount && i < MAX_PLAYERS; ++i ) {
        h = fnv1a_bytes( h, &asset.starts[i].player, sizeof( uint8_t ) );
        h = fnv1a_bytes( h, &asset.starts[i].buildX, sizeof( int32_t ) );
        h = fnv1a_bytes( h, &asset.starts[i].buildY, sizeof( int32_t ) );
    }
    h = fnv1a_bytes( h, &asset.resourceCount, sizeof( asset.resourceCount ) );
    for ( uint16_t i = 0; i < asset.resourceCount && i < MAX_RESOURCES; ++i ) {
        h = fnv1a_bytes( h, &asset.resources[i].kind, sizeof( uint8_t ) );
        h = fnv1a_bytes( h, &asset.resources[i].buildX, sizeof( int32_t ) );
        h = fnv1a_bytes( h, &asset.resources[i].buildY, sizeof( int32_t ) );
        h = fnv1a_bytes( h, &asset.resources[i].amount, sizeof( int32_t ) );
    }
    return h;
}

/*
==========================
==========================
*/
bool map_asset_validate( const MapAsset & asset, std::string * outError ) {
    if ( asset.width != MAP_BUILD_W || asset.height != MAP_BUILD_H ) {
        if ( outError ) *outError = "Map dimensions must be 64x64 build tiles.";
        return false;
    }
    if ( asset.startCount < 2 ) {
        if ( outError ) *outError = "Map must define at least 2 player start locations.";
        return false;
    }
    for ( uint8_t i = 0; i < asset.startCount; ++i ) {
        const MapStartDef & s = asset.starts[i];
        if ( s.buildX < 0 || s.buildY < 0 || s.buildX + 4 > MAP_BUILD_W || s.buildY + 3 > MAP_BUILD_H ) {
            if ( outError ) *outError = "Player start location out of map bounds.";
            return false;
        }
    }
    return true;
}

/*
==========================
==========================
*/
bool map_asset_save_json( const MapAsset & asset, const char * filePath, std::string * outError ) {
    try {
        json j;
        j["version"] = MAP_FORMAT_VERSION;
        j["name"] = asset.name;
        j["author"] = asset.author;
        j["tileset"] = asset.tileset;
        j["width"] = asset.width;
        j["height"] = asset.height;

        json terrainRows = json::array();
        json variantRows = json::array();
        for ( int32_t by = 0; by < MAP_BUILD_H; ++by ) {
            std::string tRow( (size_t) MAP_BUILD_W, 'G' );
            std::string vRow( (size_t) MAP_BUILD_W, '0' );
            for ( int32_t bx = 0; bx < MAP_BUILD_W; ++bx ) {
                int32_t idx = map_build_idx( bx, by );
                tRow[(size_t) bx] = terrain_to_char( asset.terrain[idx] );
                vRow[(size_t) bx] = (char) ( '0' + ( asset.variant[idx] & 3u ) );
            }
            terrainRows.push_back( std::move( tRow ) );
            variantRows.push_back( std::move( vRow ) );
        }
        j["terrain"] = std::move( terrainRows );
        j["variants"] = std::move( variantRows );

        json startsArr = json::array();
        for ( uint8_t i = 0; i < asset.startCount && i < MAX_PLAYERS; ++i ) {
            startsArr.push_back( {
                { "player", asset.starts[i].player },
                { "bx", asset.starts[i].buildX },
                { "by", asset.starts[i].buildY }
            } );
        }
        j["starts"] = std::move( startsArr );

        json resArr = json::array();
        for ( uint16_t i = 0; i < asset.resourceCount && i < MAX_RESOURCES; ++i ) {
            const MapResourceDef & r = asset.resources[i];
            resArr.push_back( {
                { "kind", r.kind == Resource_Geyser ? "geyser" : "mineral" },
                { "bx", r.buildX },
                { "by", r.buildY },
                { "amount", r.amount }
            } );
        }
        j["resources"] = std::move( resArr );

        std::ofstream ofs( filePath, std::ios::out | std::ios::trunc );
        if ( !ofs.is_open() ) {
            if ( outError ) *outError = std::string( "Failed to open file for writing: " ) + filePath;
            return false;
        }
        ofs << j.dump( 2 ) << '\n';
        return ofs.good();
    } catch ( const std::exception & ex ) {
        if ( outError ) *outError = ex.what();
        return false;
    }
}

/*
==========================
==========================
*/
bool map_asset_load_json( const char * filePath, MapAsset & outAsset, std::string * outError ) {
    try {
        std::ifstream ifs( filePath );
        if ( !ifs.is_open() ) {
            if ( outError ) *outError = std::string( "Failed to open map file: " ) + filePath;
            return false;
        }
        json j;
        ifs >> j;

        MapAsset loaded = {};
        loaded.version = j.value( "version", 1 );
        copy_str( loaded.name, sizeof( loaded.name ), j.value( "name", "Unnamed Map" ).c_str() );
        copy_str( loaded.author, sizeof( loaded.author ), j.value( "author", "Unknown" ).c_str() );
        copy_str( loaded.tileset, sizeof( loaded.tileset ), j.value( "tileset", "default" ).c_str() );
        loaded.width = j.value( "width", MAP_BUILD_W );
        loaded.height = j.value( "height", MAP_BUILD_H );

        if ( loaded.width != MAP_BUILD_W || loaded.height != MAP_BUILD_H ) {
            if ( outError ) *outError = "Unsupported map dimensions (expected 64x64).";
            return false;
        }

        if ( !j.contains( "terrain" ) || !j["terrain"].is_array() || j["terrain"].size() != (size_t) MAP_BUILD_H ) {
            if ( outError ) *outError = "Invalid or missing 'terrain' rows.";
            return false;
        }

        const auto & terrainRows = j["terrain"];
        const bool hasVariants = j.contains( "variants" ) && j["variants"].is_array() && j["variants"].size() == (size_t) MAP_BUILD_H;

        for ( int32_t by = 0; by < MAP_BUILD_H; ++by ) {
            const std::string tRow = terrainRows[(size_t) by].get<std::string>();
            if ( (int32_t) tRow.size() != MAP_BUILD_W ) {
                if ( outError ) *outError = "Terrain row width mismatch.";
                return false;
            }
            std::string vRow;
            if ( hasVariants ) {
                vRow = j["variants"][(size_t) by].get<std::string>();
            }
            for ( int32_t bx = 0; bx < MAP_BUILD_W; ++bx ) {
                int32_t idx = map_build_idx( bx, by );
                loaded.terrain[idx] = char_to_terrain( tRow[(size_t) bx] );
                if ( hasVariants && (int32_t) vRow.size() == MAP_BUILD_W && vRow[(size_t) bx] >= '0' && vRow[(size_t) bx] <= '3' ) {
                    loaded.variant[idx] = (uint8_t) ( vRow[(size_t) bx] - '0' );
                } else {
                    loaded.variant[idx] = (uint8_t) ( ( bx * 7 + by * 13 ) & 3 );
                }
            }
        }

        if ( j.contains( "starts" ) && j["starts"].is_array() ) {
            for ( const auto & s : j["starts"] ) {
                if ( loaded.startCount >= MAX_PLAYERS ) {
                    break;
                }
                MapStartDef def = {};
                def.player = (uint8_t) s.value( "player", (int) loaded.startCount );
                def.buildX = s.value( "bx", 0 );
                def.buildY = s.value( "by", 0 );
                loaded.starts[loaded.startCount++] = def;
            }
        }

        if ( j.contains( "resources" ) && j["resources"].is_array() ) {
            for ( const auto & r : j["resources"] ) {
                if ( loaded.resourceCount >= MAX_RESOURCES ) {
                    break;
                }
                MapResourceDef def = {};
                std::string kindStr = r.value( "kind", "mineral" );
                def.kind = ( kindStr == "geyser" ) ? Resource_Geyser : Resource_Mineral;
                def.buildX = r.value( "bx", 0 );
                def.buildY = r.value( "by", 0 );
                def.amount = r.value( "amount", def.kind == Resource_Geyser ? 2500 : 1500 );
                loaded.resources[loaded.resourceCount++] = def;
            }
        }

        outAsset = loaded;
        return true;
    } catch ( const std::exception & ex ) {
        if ( outError ) *outError = ex.what();
        return false;
    }
}
