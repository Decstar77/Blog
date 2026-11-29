#include "gfx/rt_map_render.h"

#include <cmath>
#include <raylib.h>

/*
==========================
==========================
*/
static const Texture2D & terrain_tile_texture( const SpriteBank & sprites, TileTerrain t, uint8_t variant ) {
    uint8_t v = variant & 3u;
    switch ( t ) {
        case Terrain_Dirt:  return sprites.terrainDirt[v];
        case Terrain_Metal: return sprites.terrainMetal[v];
        case Terrain_Cliff: return sprites.terrainCliff[v];
        case Terrain_Grass:
        default:            return sprites.terrainGrass[v];
    }
}

/*
==========================
Frustum-culled terrain rendering in screen/virtual canvas space (RTSGame)
==========================
*/
void render_draw_terrain_screen( const SpriteBank & sprites, const SimMap & map, float camX, float camY, float viewW, float viewH ) {
    int32_t minBx = (int32_t) floorf( camX / (float) BUILD_TILE_PX ) - 1;
    int32_t minBy = (int32_t) floorf( camY / (float) BUILD_TILE_PX ) - 1;
    int32_t maxBx = (int32_t) floorf( ( camX + viewW ) / (float) BUILD_TILE_PX ) + 1;
    int32_t maxBy = (int32_t) floorf( ( camY + viewH ) / (float) BUILD_TILE_PX ) + 1;

    if ( minBx < 0 ) minBx = 0;
    if ( minBy < 0 ) minBy = 0;
    if ( maxBx >= MAP_BUILD_W ) maxBx = MAP_BUILD_W - 1;
    if ( maxBy >= MAP_BUILD_H ) maxBy = MAP_BUILD_H - 1;

    for ( int32_t by = minBy; by <= maxBy; ++by ) {
        for ( int32_t bx = minBx; bx <= maxBx; ++bx ) {
            int32_t idx = map_build_idx( bx, by );
            const Texture2D & tex = terrain_tile_texture( sprites, map.buildTerrain[idx], map.buildVariant[idx] );
            int dx = (int) floorf( (float) ( bx * BUILD_TILE_PX ) - camX );
            int dy = (int) floorf( (float) ( by * BUILD_TILE_PX ) - camY );
            DrawTexture( tex, dx, dy, WHITE );
        }
    }
}

/*
==========================
World-space terrain rendering (inside BeginMode2D in RTSEditor)
==========================
*/
void render_draw_terrain_world( const SpriteBank & sprites, const SimMap & map, int32_t minBx, int32_t minBy, int32_t maxBx, int32_t maxBy ) {
    if ( minBx < 0 ) minBx = 0;
    if ( minBy < 0 ) minBy = 0;
    if ( maxBx >= MAP_BUILD_W ) maxBx = MAP_BUILD_W - 1;
    if ( maxBy >= MAP_BUILD_H ) maxBy = MAP_BUILD_H - 1;

    for ( int32_t by = minBy; by <= maxBy; ++by ) {
        for ( int32_t bx = minBx; bx <= maxBx; ++bx ) {
            int32_t idx = map_build_idx( bx, by );
            const Texture2D & tex = terrain_tile_texture( sprites, map.buildTerrain[idx], map.buildVariant[idx] );
            DrawTexture( tex, bx * BUILD_TILE_PX, by * BUILD_TILE_PX, WHITE );
        }
    }
}

/*
==========================
==========================
*/
void render_draw_mineral( const SpriteBank & sprites, int32_t buildX, int32_t buildY, int32_t amount, float offsetX, float offsetY, bool hovered ) {
    int sx = (int) floorf( (float) ( buildX * BUILD_TILE_PX ) - offsetX );
    int sy = (int) floorf( (float) ( buildY * BUILD_TILE_PX ) - offsetY );
    int stage = ( amount > 1000 ) ? 0 : ( amount > 450 ? 1 : 2 );
    DrawTexture( sprites.mineral[stage], sx, sy, WHITE );
    if ( hovered ) {
        DrawRectangleLines( sx, sy, 2 * BUILD_TILE_PX, 1 * BUILD_TILE_PX, { 120, 240, 255, 220 } );
    }
}

/*
==========================
==========================
*/
void render_draw_geyser( const SpriteBank & sprites, int32_t buildX, int32_t buildY, float offsetX, float offsetY, uint32_t animTick, uint32_t animSeed, bool hovered ) {
    int sx = (int) floorf( (float) ( buildX * BUILD_TILE_PX ) - offsetX );
    int sy = (int) floorf( (float) ( buildY * BUILD_TILE_PX ) - offsetY );
    DrawTexture( sprites.geyser, sx, sy, WHITE );
    int puffY = sy + 20 - (int) ( ( animTick * 2 + animSeed * 7 ) % 16 );
    DrawCircle( sx + 64 + ( ( (int) animTick / 4 + (int) animSeed ) % 5 ) - 2, puffY, 4.0f, { 104, 244, 118, 120 } );
    if ( hovered ) {
        DrawRectangleLines( sx, sy, 4 * BUILD_TILE_PX, 2 * BUILD_TILE_PX, { 112, 248, 120, 220 } );
    }
}

/*
==========================
Editor overlays: 32px build grid & 16px walkability/clearance heatmap
==========================
*/
void render_draw_map_grid_world( int32_t minBx, int32_t minBy, int32_t maxBx, int32_t maxBy, bool showBuildGrid, bool showWalkClearance, const SimMap * map ) {
    if ( minBx < 0 ) minBx = 0;
    if ( minBy < 0 ) minBy = 0;
    if ( maxBx >= MAP_BUILD_W ) maxBx = MAP_BUILD_W - 1;
    if ( maxBy >= MAP_BUILD_H ) maxBy = MAP_BUILD_H - 1;

    if ( showWalkClearance && map != nullptr ) {
        int32_t minWx = minBx * WALK_PER_BUILD;
        int32_t minWy = minBy * WALK_PER_BUILD;
        int32_t maxWx = ( maxBx + 1 ) * WALK_PER_BUILD - 1;
        int32_t maxWy = ( maxBy + 1 ) * WALK_PER_BUILD - 1;
        for ( int32_t wy = minWy; wy <= maxWy; ++wy ) {
            for ( int32_t wx = minWx; wx <= maxWx; ++wx ) {
                uint8_t c = map->walkClearance[map_walk_idx( wx, wy )];
                Color col = ( c == 0 ) ? Color { 230, 52, 52, 85 }
                          : ( c == 1 ) ? Color { 240, 200, 52, 50 }
                                       : Color { 52, 220, 96, 20 };
                DrawRectangle( wx * WALK_TILE_PX, wy * WALK_TILE_PX, WALK_TILE_PX, WALK_TILE_PX, col );
            }
        }
    }

    if ( showBuildGrid ) {
        Color gridCol = { 255, 255, 255, 34 };
        int32_t x0 = minBx * BUILD_TILE_PX;
        int32_t y0 = minBy * BUILD_TILE_PX;
        int32_t x1 = ( maxBx + 1 ) * BUILD_TILE_PX;
        int32_t y1 = ( maxBy + 1 ) * BUILD_TILE_PX;
        for ( int32_t bx = minBx; bx <= maxBx + 1; ++bx ) {
            DrawLine( bx * BUILD_TILE_PX, y0, bx * BUILD_TILE_PX, y1, gridCol );
        }
        for ( int32_t by = minBy; by <= maxBy + 1; ++by ) {
            DrawLine( x0, by * BUILD_TILE_PX, x1, by * BUILD_TILE_PX, gridCol );
        }
    }
}
