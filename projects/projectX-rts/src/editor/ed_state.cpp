#include "editor/ed_state.h"
#include "core/rt_assets.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

static constexpr size_t MAX_UNDO_HISTORY = 64;

/*
==========================
==========================
*/
void editor_set_status( EditorState & ed, const std::string & msg, float duration ) {
    ed.statusText = msg;
    ed.statusTimer = duration;
}

/*
==========================
==========================
*/
void editor_rebuild_preview( EditorState & ed ) {
    map_asset_apply_to_sim_map( ed.map, ed.previewSimMap );
    for ( uint16_t i = 0; i < ed.map.resourceCount; ++i ) {
        const MapResourceDef & r = ed.map.resources[i];
        uint8_t w = ( r.kind == Resource_Mineral ) ? 2 : 4;
        uint8_t h = ( r.kind == Resource_Mineral ) ? 1 : 2;
        map_stamp_footprint( ed.previewSimMap, r.buildX, r.buildY, w, h, true );
    }
}

/*
==========================
==========================
*/
void editor_refresh_map_list( EditorState & ed ) {
    ed.mapFiles.clear();
    std::error_code ec;
    fs::path mapsDir = fs::path( assets_root() ) / "maps";
    if ( !fs::exists( mapsDir, ec ) ) {
        return;
    }
    for ( const auto & entry : fs::directory_iterator( mapsDir, ec ) ) {
        if ( entry.is_regular_file( ec ) && entry.path().extension() == ".json" ) {
            ed.mapFiles.push_back( entry.path().filename().string() );
        }
    }
    std::sort( ed.mapFiles.begin(), ed.mapFiles.end() );
}

/*
==========================
==========================
*/
void editor_reset_camera( EditorState & ed, int screenW, int screenH ) {
    ed.cam.target = { (float) MAP_WORLD_W * 0.5f, (float) MAP_WORLD_H * 0.5f };
    ed.cam.offset = { (float) screenW * 0.5f, (float) screenH * 0.5f };
    ed.cam.rotation = 0.0f;
    ed.cam.zoom = 1.0f;
}

/*
==========================
==========================
*/
void editor_init( EditorState & ed, int screenW, int screenH ) {
    ed = {};
    ed.activeTool = Tool_Terrain;
    ed.activeTerrain = Terrain_Stone;
    ed.brushRadius = 0;
    ed.symmetry = Sym_None;
    ed.activeStartPlayer = 0;
    ed.mineralAmount = 1500;
    ed.geyserAmount = 2500;
    ed.showBuildGrid = true;
    ed.showWalkClearance = false;
    ed.showStartFootprints = true;
    snprintf( ed.fileNameBuf, sizeof( ed.fileNameBuf ), "%s", "test_map.json" );

    editor_reset_camera( ed, screenW, screenH );

    std::string defaultPath = assets_path( "maps/test_map.json" );
    if ( assets_file_exists( "maps/test_map.json" ) && editor_load_map( ed, defaultPath.c_str() ) ) {
        editor_set_status( ed, "Loaded assets/maps/test_map.json" );
    } else {
        map_asset_make_test_map( ed.map, 202u );
        editor_rebuild_preview( ed );
        ed.currentFilePath = defaultPath;
        if ( map_asset_save_json( ed.map, defaultPath.c_str() ) ) {
            ed.dirty = false;
            editor_set_status( ed, "Created assets/maps/test_map.json" );
        } else {
            editor_set_status( ed, "Loaded built-in Grass-Stone test map" );
        }
    }
    editor_refresh_map_list( ed );
}

/*
==========================
==========================
*/
void editor_push_undo( EditorState & ed ) {
    if ( ed.undoStack.size() >= MAX_UNDO_HISTORY ) {
        ed.undoStack.erase( ed.undoStack.begin() );
    }
    ed.undoStack.push_back( ed.map );
    ed.redoStack.clear();
}

void editor_undo( EditorState & ed ) {
    if ( ed.undoStack.empty() ) {
        return;
    }
    ed.redoStack.push_back( ed.map );
    ed.map = ed.undoStack.back();
    ed.undoStack.pop_back();
    ed.dirty = true;
    editor_rebuild_preview( ed );
    editor_set_status( ed, "Undo" );
}

void editor_redo( EditorState & ed ) {
    if ( ed.redoStack.empty() ) {
        return;
    }
    ed.undoStack.push_back( ed.map );
    ed.map = ed.redoStack.back();
    ed.redoStack.pop_back();
    ed.dirty = true;
    editor_rebuild_preview( ed );
    editor_set_status( ed, "Redo" );
}

/*
==========================
==========================
*/
void editor_new_map( EditorState & ed, TileTerrain fill ) {
    editor_push_undo( ed );
    map_asset_init_empty( ed.map, "Untitled Map", fill );
    ed.currentFilePath.clear();
    snprintf( ed.fileNameBuf, sizeof( ed.fileNameBuf ), "%s", "new_map.json" );
    ed.dirty = true;
    editor_rebuild_preview( ed );
    editor_set_status( ed, "Created new 64x64 map" );
}

void editor_load_default_skirmish( EditorState & ed ) {
    editor_push_undo( ed );
    map_asset_make_default_skirmish_2p( ed.map, 101u );
    ed.dirty = true;
    editor_rebuild_preview( ed );
    editor_set_status( ed, "Reset to default 2P Skirmish layout" );
}

void editor_load_test_map( EditorState & ed ) {
    editor_push_undo( ed );
    map_asset_make_test_map( ed.map, 202u );
    ed.dirty = true;
    editor_rebuild_preview( ed );
    editor_set_status( ed, "Reset to Grass-Stone Test Map template" );
}

bool editor_save_map( EditorState & ed, const char * filePath ) {
    std::string err;
    if ( !map_asset_save_json( ed.map, filePath, &err ) ) {
        editor_set_status( ed, "Save failed: " + err, 5.0f );
        return false;
    }
    ed.currentFilePath = filePath;
    ed.dirty = false;
    editor_refresh_map_list( ed );
    editor_set_status( ed, std::string( "Saved " ) + filePath );
    return true;
}

bool editor_load_map( EditorState & ed, const char * filePath ) {
    MapAsset loaded = {};
    std::string err;
    if ( !map_asset_load_json( filePath, loaded, &err ) ) {
        editor_set_status( ed, "Load failed: " + err, 5.0f );
        return false;
    }
    ed.undoStack.clear();
    ed.redoStack.clear();
    ed.map = loaded;
    ed.currentFilePath = filePath;
    fs::path p( filePath );
    snprintf( ed.fileNameBuf, sizeof( ed.fileNameBuf ), "%s", p.filename().string().c_str() );
    ed.dirty = false;
    editor_rebuild_preview( ed );
    editor_set_status( ed, std::string( "Loaded " ) + filePath );
    return true;
}

/*
==========================
Symmetry coordinate helper for a footprint of size (fw x fh)
==========================
*/
static void compute_sym_coord( SymmetryMode sym, int32_t bx, int32_t by, int32_t fw, int32_t fh, int32_t & outBx, int32_t & outBy ) {
    switch ( sym ) {
        case Sym_Rotational180:
            outBx = MAP_BUILD_W - fw - bx;
            outBy = MAP_BUILD_H - fh - by;
            break;
        case Sym_MirrorX:
            outBx = MAP_BUILD_W - fw - bx;
            outBy = by;
            break;
        case Sym_MirrorY:
            outBx = bx;
            outBy = MAP_BUILD_H - fh - by;
            break;
        case Sym_None:
        default:
            outBx = bx;
            outBy = by;
            break;
    }
}

static bool rect_overlaps( int32_t ax, int32_t ay, int32_t aw, int32_t ah, int32_t bx, int32_t by, int32_t bw, int32_t bh ) {
    return ax < bx + bw && ax + aw > bx && ay < by + bh && ay + ah > by;
}

static void erase_objects_at_tile( EditorState & ed, int32_t bx, int32_t by ) {
    uint16_t w = 0;
    for ( uint16_t i = 0; i < ed.map.resourceCount; ++i ) {
        const MapResourceDef & r = ed.map.resources[i];
        int32_t rw = ( r.kind == Resource_Mineral ) ? 2 : 4;
        int32_t rh = ( r.kind == Resource_Mineral ) ? 1 : 2;
        if ( !rect_overlaps( bx, by, 1, 1, r.buildX, r.buildY, rw, rh ) ) {
            ed.map.resources[w++] = r;
        }
    }
    ed.map.resourceCount = w;

    uint8_t sw = 0;
    for ( uint8_t i = 0; i < ed.map.startCount; ++i ) {
        const MapStartDef & s = ed.map.starts[i];
        if ( !rect_overlaps( bx, by, 1, 1, s.buildX, s.buildY, 4, 3 ) ) {
            ed.map.starts[sw++] = s;
        }
    }
    ed.map.startCount = sw;

    uint16_t uw = 0;
    for ( uint16_t i = 0; i < ed.map.unitCount; ++i ) {
        const MapUnitDef & u = ed.map.units[i];
        if ( u.buildX != bx || u.buildY != by ) {
            ed.map.units[uw++] = u;
        }
    }
    ed.map.unitCount = uw;
}

static void place_unit( EditorState & ed, EntityKind kind, uint8_t player, int32_t bx, int32_t by ) {
    if ( !map_in_build_bounds( bx, by ) ) {
        return;
    }
    for ( uint16_t i = 0; i < ed.map.unitCount; ++i ) {
        if ( ed.map.units[i].buildX == bx && ed.map.units[i].buildY == by ) {
            ed.map.units[i] = { kind, player, bx, by };
            return;
        }
    }
    if ( ed.map.unitCount < MAX_MAP_UNITS ) {
        ed.map.units[ed.map.unitCount++] = { kind, player, bx, by };
    }
}

static void place_resource( EditorState & ed, ResourceKind kind, int32_t bx, int32_t by, int32_t amount ) {
    int32_t rw = ( kind == Resource_Mineral ) ? 2 : 4;
    int32_t rh = ( kind == Resource_Mineral ) ? 1 : 2;
    if ( bx < 0 || by < 0 || bx + rw > MAP_BUILD_W || by + rh > MAP_BUILD_H ) {
        return;
    }
    // Remove overlapping resources first
    uint16_t w = 0;
    for ( uint16_t i = 0; i < ed.map.resourceCount; ++i ) {
        const MapResourceDef & r = ed.map.resources[i];
        int32_t ew = ( r.kind == Resource_Mineral ) ? 2 : 4;
        int32_t eh = ( r.kind == Resource_Mineral ) ? 1 : 2;
        if ( !rect_overlaps( bx, by, rw, rh, r.buildX, r.buildY, ew, eh ) ) {
            ed.map.resources[w++] = r;
        }
    }
    ed.map.resourceCount = w;

    if ( ed.map.resourceCount < MAX_RESOURCES ) {
        ed.map.resources[ed.map.resourceCount++] = { kind, bx, by, amount };
    }
}

static void place_start( EditorState & ed, uint8_t player, int32_t bx, int32_t by ) {
    if ( bx < 0 || by < 0 || bx + 4 > MAP_BUILD_W || by + 3 > MAP_BUILD_H ) {
        return;
    }
    for ( uint8_t i = 0; i < ed.map.startCount; ++i ) {
        if ( ed.map.starts[i].player == player ) {
            ed.map.starts[i].buildX = bx;
            ed.map.starts[i].buildY = by;
            return;
        }
    }
    if ( ed.map.startCount < MAX_PLAYERS ) {
        ed.map.starts[ed.map.startCount++] = { player, bx, by };
    }
}

/*
==========================
==========================
*/
void editor_apply_tool_at( EditorState & ed, int32_t bx, int32_t by ) {
    if ( !map_in_build_bounds( bx, by ) ) {
        return;
    }

    if ( ed.activeTool == Tool_Terrain ) {
        int32_t r = ed.brushRadius;
        for ( int32_t dy = -r; dy <= r; ++dy ) {
            for ( int32_t dx = -r; dx <= r; ++dx ) {
                int32_t tx = bx + dx;
                int32_t ty = by + dy;
                if ( map_in_build_bounds( tx, ty ) ) {
                    ed.map.terrain[map_build_idx( tx, ty )] = ed.activeTerrain;
                }
                if ( ed.symmetry != Sym_None ) {
                    int32_t sx = 0, sy = 0;
                    compute_sym_coord( ed.symmetry, tx, ty, 1, 1, sx, sy );
                    if ( map_in_build_bounds( sx, sy ) ) {
                        ed.map.terrain[map_build_idx( sx, sy )] = ed.activeTerrain;
                    }
                }
            }
        }
    } else if ( ed.activeTool == Tool_Mineral || ed.activeTool == Tool_Geyser ) {
        ResourceKind kind = ( ed.activeTool == Tool_Mineral ) ? Resource_Mineral : Resource_Geyser;
        int32_t rw = ( kind == Resource_Mineral ) ? 2 : 4;
        int32_t rh = ( kind == Resource_Mineral ) ? 1 : 2;
        int32_t amt = ( kind == Resource_Mineral ) ? ed.mineralAmount : ed.geyserAmount;
        place_resource( ed, kind, bx, by, amt );
        if ( ed.symmetry != Sym_None ) {
            int32_t sx = 0, sy = 0;
            compute_sym_coord( ed.symmetry, bx, by, rw, rh, sx, sy );
            if ( sx != bx || sy != by ) {
                place_resource( ed, kind, sx, sy, amt );
            }
        }
    } else if ( ed.activeTool == Tool_StartLocation ) {
        place_start( ed, ed.activeStartPlayer, bx, by );
        if ( ed.symmetry != Sym_None ) {
            uint8_t otherPlayer = (uint8_t) ( ed.activeStartPlayer ^ 1u );
            if ( otherPlayer < MAX_PLAYERS ) {
                int32_t sx = 0, sy = 0;
                compute_sym_coord( ed.symmetry, bx, by, 4, 3, sx, sy );
                place_start( ed, otherPlayer, sx, sy );
            }
        }
    } else if ( ed.activeTool == Tool_Marine ) {
        place_unit( ed, Entity_Marine, ed.activeStartPlayer, bx, by );
        if ( ed.symmetry != Sym_None ) {
            uint8_t otherPlayer = (uint8_t) ( ed.activeStartPlayer ^ 1u );
            if ( otherPlayer < MAX_PLAYERS ) {
                int32_t sx = 0, sy = 0;
                compute_sym_coord( ed.symmetry, bx, by, 1, 1, sx, sy );
                place_unit( ed, Entity_Marine, otherPlayer, sx, sy );
            }
        }
    } else if ( ed.activeTool == Tool_Eraser ) {
        erase_objects_at_tile( ed, bx, by );
        if ( ed.symmetry != Sym_None ) {
            int32_t sx = 0, sy = 0;
            compute_sym_coord( ed.symmetry, bx, by, 1, 1, sx, sy );
            erase_objects_at_tile( ed, sx, sy );
        }
    }

    ed.dirty = true;
    editor_rebuild_preview( ed );
}
