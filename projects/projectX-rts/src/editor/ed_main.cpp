#include "core/rt_assets.h"
#include "core/rt_defs.h"
#include "editor/ed_state.h"
#include "editor/ed_ui.h"
#include "gfx/rt_map_render.h"
#include "gfx/rt_sprites.h"

#include <cmath>
#include <cstdio>
#include <imgui.h>
#include <raylib.h>
#include <rlImGui.h>

/*
==========================
==========================
*/
static void draw_tool_preview( const EditorState & ed, const SpriteBank & sprites, int32_t bx, int32_t by ) {
    if ( !map_in_build_bounds( bx, by ) ) {
        return;
    }

    if ( ed.activeTool == Tool_Terrain ) {
        int32_t r = ed.brushRadius;
        int32_t x0 = ( bx - r ) * BUILD_TILE_PX;
        int32_t y0 = ( by - r ) * BUILD_TILE_PX;
        int32_t sz = ( r * 2 + 1 ) * BUILD_TILE_PX;
        DrawRectangle( x0, y0, sz, sz, { 255, 255, 255, 40 } );
        DrawRectangleLines( x0, y0, sz, sz, { 255, 240, 120, 230 } );
    } else if ( ed.activeTool == Tool_Mineral ) {
        DrawTexture( sprites.mineral[0], bx * BUILD_TILE_PX, by * BUILD_TILE_PX, { 180, 245, 255, 170 } );
        DrawRectangleLines( bx * BUILD_TILE_PX, by * BUILD_TILE_PX, 2 * BUILD_TILE_PX, 1 * BUILD_TILE_PX, { 120, 240, 255, 230 } );
    } else if ( ed.activeTool == Tool_Geyser ) {
        DrawTexture( sprites.geyser, bx * BUILD_TILE_PX, by * BUILD_TILE_PX, { 180, 255, 180, 170 } );
        DrawRectangleLines( bx * BUILD_TILE_PX, by * BUILD_TILE_PX, 4 * BUILD_TILE_PX, 2 * BUILD_TILE_PX, { 112, 248, 120, 230 } );
    } else if ( ed.activeTool == Tool_StartLocation ) {
        const Texture2D & ccTex = sprites.entitySprites[ed.activeStartPlayer % MAX_PLAYERS][Entity_CommandCenter];
        DrawTexture( ccTex, bx * BUILD_TILE_PX, by * BUILD_TILE_PX, { 255, 255, 255, 160 } );
        DrawRectangleLines( bx * BUILD_TILE_PX, by * BUILD_TILE_PX, 4 * BUILD_TILE_PX, 3 * BUILD_TILE_PX, team_color_primary( ed.activeStartPlayer ) );
    } else if ( ed.activeTool == Tool_Marine ) {
        float cx = (float) ( bx * BUILD_TILE_PX + BUILD_TILE_PX / 2 );
        float cy = (float) ( by * BUILD_TILE_PX + BUILD_TILE_PX / 2 );
        render_draw_unit_sprite( sprites, Entity_Marine, ed.activeStartPlayer, 2, cx, cy, { 255, 255, 255, 190 } );
        DrawRectangleLines( bx * BUILD_TILE_PX, by * BUILD_TILE_PX, BUILD_TILE_PX, BUILD_TILE_PX, team_color_primary( ed.activeStartPlayer ) );
    } else if ( ed.activeTool == Tool_Eraser ) {
        DrawRectangle( bx * BUILD_TILE_PX, by * BUILD_TILE_PX, BUILD_TILE_PX, BUILD_TILE_PX, { 240, 64, 64, 90 } );
        DrawRectangleLines( bx * BUILD_TILE_PX, by * BUILD_TILE_PX, BUILD_TILE_PX, BUILD_TILE_PX, { 255, 80, 80, 240 } );
    }
}

/*
==========================
==========================
*/
int main() {
    SetConfigFlags( FLAG_WINDOW_RESIZABLE );
    InitWindow( 1440, 900, "ProjectX RTS — Map Editor" );
    SetWindowMinSize( 1024, 640 );
    SetExitKey( KEY_NULL );
    SetTargetFPS( 120 );

    rlImGuiSetup( true );

    SpriteBank sprites = {};
    sprites_init( sprites );

    EditorState ed;
    editor_init( ed, GetScreenWidth(), GetScreenHeight() );

    double tickAccum = 0.0;

    while ( !WindowShouldClose() ) {
        float dt = GetFrameTime();
        if ( dt > 0.1f ) dt = 0.1f;
        if ( ed.statusTimer > 0.0f ) ed.statusTimer -= dt;

        tickAccum += (double) dt;
        if ( tickAccum >= 0.05 ) {
            tickAccum -= 0.05;
            ed.animTick++;
        }

        int screenW = GetScreenWidth();
        int screenH = GetScreenHeight();

        ImGuiIO & io = ImGui::GetIO();
        bool mouseCaptured = io.WantCaptureMouse;
        bool kbdCaptured = io.WantCaptureKeyboard;

        // Global shortcuts
        bool ctrl = IsKeyDown( KEY_LEFT_CONTROL ) || IsKeyDown( KEY_RIGHT_CONTROL );
        if ( ctrl && IsKeyPressed( KEY_Z ) ) {
            editor_undo( ed );
        }
        if ( ctrl && IsKeyPressed( KEY_Y ) ) {
            editor_redo( ed );
        }
        if ( ctrl && IsKeyPressed( KEY_S ) ) {
            std::string path = ed.currentFilePath.empty()
                ? assets_path( ( std::string( "maps/" ) + ed.fileNameBuf ).c_str() )
                : ed.currentFilePath;
            editor_save_map( ed, path.c_str() );
        }

        if ( !kbdCaptured ) {
            if ( IsKeyPressed( KEY_G ) ) ed.showBuildGrid = !ed.showBuildGrid;
            if ( IsKeyPressed( KEY_C ) ) ed.showWalkClearance = !ed.showWalkClearance;
            if ( IsKeyPressed( KEY_R ) ) editor_reset_camera( ed, screenW, screenH );

            float panSpeed = ( 560.0f / ed.cam.zoom ) * dt;
            if ( IsKeyDown( KEY_W ) || IsKeyDown( KEY_UP ) )    ed.cam.target.y -= panSpeed;
            if ( IsKeyDown( KEY_S ) || IsKeyDown( KEY_DOWN ) )  ed.cam.target.y += panSpeed;
            if ( IsKeyDown( KEY_A ) || IsKeyDown( KEY_LEFT ) )  ed.cam.target.x -= panSpeed;
            if ( IsKeyDown( KEY_D ) || IsKeyDown( KEY_RIGHT ) ) ed.cam.target.x += panSpeed;
        }

        Vector2 mouseScreen = GetMousePosition();
        Vector2 mouseWorld = GetScreenToWorld2D( mouseScreen, ed.cam );
        int32_t hoverBx = (int32_t) floorf( mouseWorld.x / (float) BUILD_TILE_PX );
        int32_t hoverBy = (int32_t) floorf( mouseWorld.y / (float) BUILD_TILE_PX );

        if ( !mouseCaptured ) {
            // Zoom toward mouse cursor
            float wheel = GetMouseWheelMove();
            if ( wheel != 0.0f ) {
                Vector2 worldBefore = GetScreenToWorld2D( mouseScreen, ed.cam );
                ed.cam.zoom *= ( wheel > 0.0f ) ? 1.15f : ( 1.0f / 1.15f );
                if ( ed.cam.zoom < 0.25f ) ed.cam.zoom = 0.25f;
                if ( ed.cam.zoom > 4.0f )  ed.cam.zoom = 4.0f;
                Vector2 worldAfter = GetScreenToWorld2D( mouseScreen, ed.cam );
                ed.cam.target.x += ( worldBefore.x - worldAfter.x );
                ed.cam.target.y += ( worldBefore.y - worldAfter.y );
            }

            // Middle or right mouse drag pan
            if ( IsMouseButtonDown( MOUSE_BUTTON_MIDDLE ) || IsMouseButtonDown( MOUSE_BUTTON_RIGHT ) ) {
                Vector2 delta = GetMouseDelta();
                ed.cam.target.x -= delta.x / ed.cam.zoom;
                ed.cam.target.y -= delta.y / ed.cam.zoom;
            }

            // Paint / place with left mouse
            if ( IsMouseButtonPressed( MOUSE_BUTTON_LEFT ) ) {
                editor_push_undo( ed );
                ed.paintingStroke = true;
                editor_apply_tool_at( ed, hoverBx, hoverBy );
            } else if ( IsMouseButtonDown( MOUSE_BUTTON_LEFT ) && ed.paintingStroke ) {
                if ( ed.activeTool == Tool_Terrain || ed.activeTool == Tool_Eraser ) {
                    editor_apply_tool_at( ed, hoverBx, hoverBy );
                }
            }
        }
        if ( IsMouseButtonReleased( MOUSE_BUTTON_LEFT ) ) {
            ed.paintingStroke = false;
        }

        // Compute visible tile bounds for frustum culling
        Vector2 topLeft = GetScreenToWorld2D( { 0.0f, 0.0f }, ed.cam );
        Vector2 botRight = GetScreenToWorld2D( { (float) screenW, (float) screenH }, ed.cam );
        int32_t minBx = (int32_t) floorf( topLeft.x / (float) BUILD_TILE_PX ) - 1;
        int32_t minBy = (int32_t) floorf( topLeft.y / (float) BUILD_TILE_PX ) - 1;
        int32_t maxBx = (int32_t) floorf( botRight.x / (float) BUILD_TILE_PX ) + 1;
        int32_t maxBy = (int32_t) floorf( botRight.y / (float) BUILD_TILE_PX ) + 1;

        BeginDrawing();
        ClearBackground( { 18, 20, 24, 255 } );

        BeginMode2D( ed.cam );
        {
            // Map outer frame
            DrawRectangleLines( -1, -1, MAP_WORLD_W + 2, MAP_WORLD_H + 2, { 120, 140, 160, 255 } );

            // Shared RTSGfx terrain renderer
            render_draw_terrain_world( sprites, ed.previewSimMap, minBx, minBy, maxBx, maxBy );

            // Shared RTSGfx resources
            for ( uint16_t i = 0; i < ed.map.resourceCount; ++i ) {
                const MapResourceDef & r = ed.map.resources[i];
                if ( r.kind == Resource_Mineral ) {
                    render_draw_mineral( sprites, r.buildX, r.buildY, r.amount, 0.0f, 0.0f, false );
                } else {
                    render_draw_geyser( sprites, r.buildX, r.buildY, 0.0f, 0.0f, ed.animTick, i, false );
                }
            }

            // Player start locations (preview Command Center + label)
            if ( ed.showStartFootprints ) {
                for ( uint8_t i = 0; i < ed.map.startCount; ++i ) {
                    const MapStartDef & s = ed.map.starts[i];
                    int32_t sx = s.buildX * BUILD_TILE_PX;
                    int32_t sy = s.buildY * BUILD_TILE_PX;
                    const Texture2D & ccTex = sprites.entitySprites[s.player % MAX_PLAYERS][Entity_CommandCenter];
                    DrawTexture( ccTex, sx, sy, { 255, 255, 255, 210 } );
                    DrawRectangleLines( sx, sy, 4 * BUILD_TILE_PX, 3 * BUILD_TILE_PX, team_color_primary( s.player ) );
                    char tag[16];
                    snprintf( tag, sizeof( tag ), "P%u START", (unsigned) ( s.player + 1 ) );
                    DrawRectangle( sx + 4, sy + 4, 62, 16, { 10, 12, 16, 200 } );
                    DrawText( tag, sx + 8, sy + 7, 10, team_color_primary( s.player ) );
                }
            }

            // Pre-placed units (e.g. Terran Marines)
            for ( uint16_t i = 0; i < ed.map.unitCount; ++i ) {
                const MapUnitDef & u = ed.map.units[i];
                float cx = (float) ( u.buildX * BUILD_TILE_PX + BUILD_TILE_PX / 2 );
                float cy = (float) ( u.buildY * BUILD_TILE_PX + BUILD_TILE_PX / 2 );
                DrawEllipse( (int) cx, (int) cy + 4, 8.0f, 4.5f, { 14, 16, 18, 130 } );
                render_draw_unit_sprite( sprites, u.kind, u.player, 2, cx, cy, WHITE );
            }

            // Build grid & walkability clearance heatmap
            render_draw_map_grid_world( minBx, minBy, maxBx, maxBy, ed.showBuildGrid, ed.showWalkClearance, &ed.previewSimMap );

            // Tool cursor preview
            if ( !mouseCaptured ) {
                draw_tool_preview( ed, sprites, hoverBx, hoverBy );
            }
        }
        EndMode2D();

        rlImGuiBegin();
        editor_draw_ui( ed, screenW, screenH, hoverBx, hoverBy );
        rlImGuiEnd();

        EndDrawing();
    }

    sprites_shutdown( sprites );
    rlImGuiShutdown();
    CloseWindow();
    return 0;
}
