#include "game/rt_hud.h"
#include "core/rt_assets.h"
#include "sim/rt_map_io.h"

#include <cstdio>
#include <cstring>

static constexpr Rectangle MINIMAP_RECT = { 4.0f, (float) VIEWPORT_H + 4.0f, 84.0f, 84.0f };

/*
==========================
==========================
*/
void hud_init( HudState & hud ) {
    memset( &hud, 0, sizeof( HudState ) );
    hud.screen = AppScreen_Menu;
    snprintf( hud.joinIp, sizeof( hud.joinIp ), "127.0.0.1" );
    hud.port = NET_DEFAULT_PORT;
}

void hud_set_status( HudState & hud, const char * msg, float duration ) {
    snprintf( hud.statusMsg, sizeof( hud.statusMsg ), "%s", msg );
    hud.statusTimer = duration;
}

static bool point_in_rect( Vector2 p, Rectangle r ) {
    return p.x >= r.x && p.x <= r.x + r.width && p.y >= r.y && p.y <= r.y + r.height;
}

static bool ui_button( Rectangle r, const char * label, Vector2 mouse, bool enabled = true, Color accent = { 52, 62, 76, 255 } ) {
    bool hover = enabled && point_in_rect( mouse, r );
    Color bg = !enabled ? Color { 34, 38, 44, 255 } : ( hover ? Color { 78, 92, 112, 255 } : accent );
    Color border = !enabled ? Color { 58, 62, 68, 255 } : ( hover ? Color { 148, 212, 255, 255 } : Color { 98, 112, 130, 255 } );
    DrawRectangleRec( r, bg );
    DrawRectangleLinesEx( r, 1.0f, border );
    int tw = MeasureText( label, 10 );
    int tx = (int) ( r.x + ( r.width - (float) tw ) * 0.5f );
    int ty = (int) ( r.y + ( r.height - 10.0f ) * 0.5f );
    DrawText( label, tx, ty, 10, enabled ? WHITE : GRAY );
    return hover && IsMouseButtonPressed( MOUSE_BUTTON_LEFT );
}

/*
==========================
Startup Menu & ENet Lobby Screen
==========================
*/
void hud_update_and_draw_menu( HudState & hud, LockstepSession & ls, SimState & sim, InputState & input, GameCamera & cam, Vector2 mouseVirtual, float dt ) {
    if ( hud.statusTimer > 0.0f ) {
        hud.statusTimer -= dt;
    }

    ClearBackground( { 18, 22, 28, 255 } );

    // Decorative pixel grid background
    for ( int x = 0; x < VIRTUAL_W; x += 32 ) {
        DrawLine( x, 0, x, VIRTUAL_H, { 26, 32, 40, 255 } );
    }
    for ( int y = 0; y < VIRTUAL_H; y += 32 ) {
        DrawLine( 0, y, VIRTUAL_W, y, { 26, 32, 40, 255 } );
    }

    // Center panel
    Rectangle panel = { 160, 44, 320, 268 };
    DrawRectangleRec( panel, { 28, 34, 44, 245 } );
    DrawRectangleLinesEx( panel, 2.0f, { 82, 104, 132, 255 } );

    const char * title = "PROJECT X // PIXEL RTS";
    DrawText( title, 320 - MeasureText( title, 20 ) / 2, 62, 20, { 236, 204, 86, 255 } );
    const char * sub = "Deterministic Lockstep + Flow-Field RTS (ENet)";
    DrawText( sub, 320 - MeasureText( sub, 10 ) / 2, 88, 10, { 150, 174, 198, 255 } );

    if ( hud.screen == AppScreen_Menu ) {
        if ( ui_button( { 200, 114, 240, 28 }, "SOLO TEST MAP (P1 / P2 TAB)", mouseVirtual, true, { 48, 86, 62, 255 } ) ) {
            MapAsset mapAsset = {};
            std::string testMapPath = assets_path( "maps/test_map.json" );
            if ( !assets_file_exists( "maps/test_map.json" ) || !map_asset_load_json( testMapPath.c_str(), mapAsset ) ) {
                map_asset_make_test_map( mapAsset, 202u );
                map_asset_save_json( mapAsset, testMapPath.c_str() );
            }
            lockstep_start_solo_map( ls, sim, mapAsset, 1337u );
            input_init( input, 0 );
            camera_center_on( cam, fx_to_float( sim.players[0].startPos.x ), fx_to_float( sim.players[0].startPos.y ) );
            hud.screen = AppScreen_InGame;
            return;
        }

        if ( ui_button( { 200, 152, 240, 28 }, "HOST MULTIPLAYER (ENet :7777)", mouseVirtual, true, { 54, 72, 106, 255 } ) ) {
            if ( lockstep_host_enet( ls, hud.port, 2 ) ) {
                hud.screen = AppScreen_LobbyHost;
            } else {
                hud_set_status( hud, "Failed to bind ENet UDP port 7777!" );
            }
            return;
        }

        // Editable IP box
        DrawText( "Host IP Address:", 200, 192, 10, LIGHTGRAY );
        Rectangle ipBox = { 200, 206, 150, 24 };
        DrawRectangleRec( ipBox, hud.editingIp ? Color { 36, 48, 64, 255 } : Color { 22, 26, 34, 255 } );
        DrawRectangleLinesEx( ipBox, 1.0f, hud.editingIp ? Color { 120, 208, 255, 255 } : Color { 80, 92, 110, 255 } );
        DrawText( hud.joinIp, 206, 213, 10, WHITE );
        if ( IsMouseButtonPressed( MOUSE_BUTTON_LEFT ) ) {
            hud.editingIp = point_in_rect( mouseVirtual, ipBox );
        }
        if ( hud.editingIp ) {
            int ch = GetCharPressed();
            while ( ch > 0 ) {
                size_t len = strlen( hud.joinIp );
                if ( ( ( ch >= '0' && ch <= '9' ) || ch == '.' || ( ch >= 'a' && ch <= 'z' ) ) && len < sizeof( hud.joinIp ) - 2 ) {
                    hud.joinIp[len] = (char) ch;
                    hud.joinIp[len + 1] = '\0';
                }
                ch = GetCharPressed();
            }
            if ( IsKeyPressed( KEY_BACKSPACE ) ) {
                size_t len = strlen( hud.joinIp );
                if ( len > 0 ) {
                    hud.joinIp[len - 1] = '\0';
                }
            }
        }

        if ( ui_button( { 358, 206, 82, 24 }, "JOIN", mouseVirtual, true, { 92, 64, 52, 255 } ) ||
             ( hud.editingIp && IsKeyPressed( KEY_ENTER ) ) ) {
            if ( lockstep_join_enet( ls, hud.joinIp, hud.port ) ) {
                hud.screen = AppScreen_LobbyJoin;
            } else {
                hud_set_status( hud, "Failed to initiate ENet connection!" );
            }
            return;
        }

        DrawText( "Controls: LMB Box-Select | RMB Smart Order | A Attack-Move", 174, 254, 10, { 130, 146, 162, 255 } );
        DrawText( "B Build (C/S/R/B/F) | W/M/T Train | Ctrl+1-9 Groups | Arrows Pan", 168, 268, 10, { 130, 146, 162, 255 } );
    } else if ( hud.screen == AppScreen_LobbyHost ) {
        DrawText( "HOSTING ENet LOBBY (UDP :7777)", 224, 120, 10, { 120, 224, 144, 255 } );

        char buf[64];
        snprintf( buf, sizeof( buf ), "Connected Players: %d / 2", (int) ls.playerCount );
        DrawText( buf, 250, 146, 10, WHITE );
        DrawText( "P1 (Red):  Host [Ready]", 220, 168, 10, team_color_primary( 0 ) );
        DrawText( ls.playerCount >= 2 ? "P2 (Blue): Connected [Ready]" : "P2 (Blue): Waiting for peer...", 220, 184, 10,
                  ls.playerCount >= 2 ? team_color_primary( 1 ) : GRAY );

        bool canStart = ( ls.playerCount >= 2 );
        if ( ui_button( { 210, 214, 220, 28 }, "START 2P MATCH", mouseVirtual, canStart, { 48, 112, 64, 255 } ) ) {
            if ( lockstep_host_start_match( ls, sim, 4242u ) ) {
                input_init( input, ls.localPlayerId );
                camera_center_on( cam, fx_to_float( sim.players[ls.localPlayerId].startPos.x ), fx_to_float( sim.players[ls.localPlayerId].startPos.y ) );
                hud.screen = AppScreen_InGame;
                return;
            }
        }
        if ( ui_button( { 260, 254, 120, 22 }, "CANCEL", mouseVirtual ) ) {
            lockstep_shutdown( ls );
            hud.screen = AppScreen_Menu;
        }
    } else if ( hud.screen == AppScreen_LobbyJoin ) {
        if ( ls.phase == Lockstep_Running ) {
            input_init( input, ls.localPlayerId );
            camera_center_on( cam, fx_to_float( sim.players[ls.localPlayerId].startPos.x ), fx_to_float( sim.players[ls.localPlayerId].startPos.y ) );
            hud.screen = AppScreen_InGame;
            return;
        }

        char buf[96];
        snprintf( buf, sizeof( buf ), "Connecting to %s:%u ...", hud.joinIp, (unsigned) hud.port );
        DrawText( buf, 224, 134, 10, WHITE );
        if ( ls.phase == Lockstep_LobbyClientReady ) {
            snprintf( buf, sizeof( buf ), "Connected as Player %d! Waiting for Host to start...", (int) ls.localPlayerId + 1 );
            DrawText( buf, 188, 160, 10, { 112, 236, 138, 255 } );
        } else {
            DrawText( "Handshaking with ENet host...", 234, 160, 10, { 236, 204, 86, 255 } );
        }

        if ( ui_button( { 260, 224, 120, 24 }, "DISCONNECT", mouseVirtual ) ) {
            lockstep_shutdown( ls );
            hud.screen = AppScreen_Menu;
        }
    }

    if ( hud.statusTimer > 0.0f ) {
        int tw = MeasureText( hud.statusMsg, 10 );
        DrawText( hud.statusMsg, 320 - tw / 2, 294, 10, { 255, 112, 96, 255 } );
    }
}

/*
==========================
Interactive HUD handling (Minimap, Wireframe clicks, Command Card, Victory return)
Returns true if HUD consumed the mouse
==========================
*/
bool hud_update_ingame( HudState & hud, const SimState & sim, LockstepSession & ls, InputState & input, GameCamera & cam, Vector2 mouseVirtual, float dt ) {
    if ( hud.statusTimer > 0.0f ) {
        hud.statusTimer -= dt;
    }

    // Victory / Defeat modal overlay
    if ( sim.winnerPlayer != -1 ) {
        Rectangle btn = { 250, 186, 140, 26 };
        if ( point_in_rect( mouseVirtual, btn ) && IsMouseButtonPressed( MOUSE_BUTTON_LEFT ) ) {
            lockstep_shutdown( ls );
            hud.screen = AppScreen_Menu;
        }
        return true;
    }

    // Top-left menu exit button
    Rectangle menuBtn = { 4, 4, 44, 14 };
    if ( point_in_rect( mouseVirtual, menuBtn ) ) {
        if ( IsMouseButtonPressed( MOUSE_BUTTON_LEFT ) ) {
            lockstep_shutdown( ls );
            hud.screen = AppScreen_Menu;
        }
        return true;
    }

    // Minimap interactions
    bool inMinimap = point_in_rect( mouseVirtual, MINIMAP_RECT );
    if ( inMinimap && IsMouseButtonPressed( MOUSE_BUTTON_LEFT ) ) {
        float u = ( mouseVirtual.x - MINIMAP_RECT.x ) / MINIMAP_RECT.width;
        float v = ( mouseVirtual.y - MINIMAP_RECT.y ) / MINIMAP_RECT.height;
        float wx = u * (float) MAP_WORLD_W;
        float wy = v * (float) MAP_WORLD_H;

        if ( input.mode == InputMode_AttackMove ) {
            bool shiftDown = IsKeyDown( KEY_LEFT_SHIFT ) || IsKeyDown( KEY_RIGHT_SHIFT );
            input_emit_unit_cmd( input, ls, Cmd_AttackMove, fx_from_float( wx ).raw, fx_from_float( wy ).raw, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, 0, shiftDown );
            input.mode = InputMode_Normal;
        } else if ( input.mode == InputMode_Patrol ) {
            bool shiftDown = IsKeyDown( KEY_LEFT_SHIFT ) || IsKeyDown( KEY_RIGHT_SHIFT );
            input_emit_unit_cmd( input, ls, Cmd_Patrol, fx_from_float( wx ).raw, fx_from_float( wy ).raw, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, 0, shiftDown );
            input.mode = InputMode_Normal;
        } else {
            hud.draggingMinimap = true;
            camera_center_on( cam, wx, wy );
        }
        return true;
    }
    if ( IsMouseButtonReleased( MOUSE_BUTTON_LEFT ) ) {
        hud.draggingMinimap = false;
    }
    if ( hud.draggingMinimap ) {
        float u = ( mouseVirtual.x - MINIMAP_RECT.x ) / MINIMAP_RECT.width;
        float v = ( mouseVirtual.y - MINIMAP_RECT.y ) / MINIMAP_RECT.height;
        if ( u < 0.0f ) u = 0.0f;
        if ( u > 1.0f ) u = 1.0f;
        if ( v < 0.0f ) v = 0.0f;
        if ( v > 1.0f ) v = 1.0f;
        camera_center_on( cam, u * (float) MAP_WORLD_W, v * (float) MAP_WORLD_H );
        return true;
    }
    if ( inMinimap && IsMouseButtonPressed( MOUSE_BUTTON_RIGHT ) ) {
        float u = ( mouseVirtual.x - MINIMAP_RECT.x ) / MINIMAP_RECT.width;
        float v = ( mouseVirtual.y - MINIMAP_RECT.y ) / MINIMAP_RECT.height;
        float wx = u * (float) MAP_WORLD_W;
        float wy = v * (float) MAP_WORLD_H;
        bool shiftDown = IsKeyDown( KEY_LEFT_SHIFT ) || IsKeyDown( KEY_RIGHT_SHIFT );
        input_emit_unit_cmd( input, ls, Cmd_Move, fx_from_float( wx ).raw, fx_from_float( wy ).raw, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, 0, shiftDown );
        return true;
    }

    // Bottom HUD console click handling (Command card & multi-selection badges)
    if ( mouseVirtual.y >= (float) VIEWPORT_H ) {
        // Multi-selection wireframe clicks
        if ( input.selection.count > 1 && IsMouseButtonPressed( MOUSE_BUTTON_LEFT ) ) {
            bool shiftDown = IsKeyDown( KEY_LEFT_SHIFT ) || IsKeyDown( KEY_RIGHT_SHIFT );
            int shown = input.selection.count < 24 ? (int) input.selection.count : 24;
            for ( int i = 0; i < shown; ++i ) {
                int col = i % 8;
                int row = i / 8;
                Rectangle box = { (float) ( 104 + col * 44 ), (float) ( VIEWPORT_H + 10 + row * 25 ), 40, 21 };
                if ( point_in_rect( mouseVirtual, box ) ) {
                    EntityId clicked = input.selection.ids[i];
                    if ( shiftDown ) {
                        input.selection.ids[i] = input.selection.ids[--input.selection.count];
                    } else {
                        input.selection.count = 1;
                        input.selection.ids[0] = clicked;
                    }
                    break;
                }
            }
        }

        // Single building training queue cancel click
        if ( input.selection.count == 1 && IsMouseButtonPressed( MOUSE_BUTTON_LEFT ) ) {
            const Entity * e = sim_get_entity( sim, input.selection.ids[0] );
            if ( e && e->owner == input.activePlayer && entity_def( e->kind ).isBuilding && e->trainCount > 0 ) {
                for ( uint8_t q = 0; q < e->trainCount; ++q ) {
                    Rectangle qBox = { (float) ( 246 + q * 34 ), (float) ( VIEWPORT_H + 54 ), 30, 22 };
                    if ( point_in_rect( mouseVirtual, qBox ) ) {
                        input_trigger_cancel_train( input, ls, q );
                        break;
                    }
                }
            }
        }

        // 3x3 Command Card clicks (x=492..636, y=VIEWPORT_H+6..+88)
        if ( IsMouseButtonPressed( MOUSE_BUTTON_LEFT ) && input.selection.count > 0 ) {
            bool hasOwnUnits = false;
            bool hasWorker = false;
            bool hasCC = false;
            bool hasRax = false;
            bool hasFac = false;
            for ( uint16_t i = 0; i < input.selection.count; ++i ) {
                const Entity * e = sim_get_entity( sim, input.selection.ids[i] );
                if ( !e || e->owner != input.activePlayer ) {
                    continue;
                }
                if ( entity_kind_is_unit( e->kind ) ) {
                    hasOwnUnits = true;
                    if ( e->kind == Entity_Worker ) hasWorker = true;
                } else if ( !e->underConstruction ) {
                    if ( e->kind == Entity_CommandCenter ) hasCC = true;
                    if ( e->kind == Entity_Barracks ) hasRax = true;
                    if ( e->kind == Entity_Factory ) hasFac = true;
                }
            }

            auto card_rect = []( int slot ) -> Rectangle {
                int c = slot % 3;
                int r = slot / 3;
                return { (float) ( 494 + c * 47 ), (float) ( VIEWPORT_H + 7 + r * 27 ), 44, 24 };
            };

            if ( input.mode == InputMode_BuildMenu ) {
                if ( point_in_rect( mouseVirtual, card_rect( 0 ) ) ) input_trigger_build_mode( input, Entity_CommandCenter );
                if ( point_in_rect( mouseVirtual, card_rect( 1 ) ) ) input_trigger_build_mode( input, Entity_SupplyDepot );
                if ( point_in_rect( mouseVirtual, card_rect( 2 ) ) ) input_trigger_build_mode( input, Entity_Refinery );
                if ( point_in_rect( mouseVirtual, card_rect( 3 ) ) ) input_trigger_build_mode( input, Entity_Barracks );
                if ( point_in_rect( mouseVirtual, card_rect( 4 ) ) ) input_trigger_build_mode( input, Entity_Factory );
                if ( point_in_rect( mouseVirtual, card_rect( 8 ) ) ) input.mode = InputMode_Normal;
            } else if ( hasOwnUnits ) {
                if ( point_in_rect( mouseVirtual, card_rect( 0 ) ) ) input_emit_unit_cmd( input, ls, Cmd_Stop, 0, 0, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, 0, false );
                if ( point_in_rect( mouseVirtual, card_rect( 1 ) ) ) input_emit_unit_cmd( input, ls, Cmd_HoldPosition, 0, 0, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, 0, false );
                if ( point_in_rect( mouseVirtual, card_rect( 2 ) ) ) input.mode = InputMode_Patrol;
                if ( point_in_rect( mouseVirtual, card_rect( 3 ) ) ) input.mode = InputMode_AttackMove;
                if ( hasWorker && point_in_rect( mouseVirtual, card_rect( 6 ) ) ) input.mode = InputMode_BuildMenu;
            } else {
                if ( hasCC && point_in_rect( mouseVirtual, card_rect( 0 ) ) ) input_trigger_train( input, ls, Entity_Worker );
                if ( hasRax && point_in_rect( mouseVirtual, card_rect( 1 ) ) ) input_trigger_train( input, ls, Entity_Marine );
                if ( hasFac && point_in_rect( mouseVirtual, card_rect( 2 ) ) ) input_trigger_train( input, ls, Entity_Tank );
            }
        }
        return true;
    }

    return false;
}

/*
==========================
Draw Command Card Button with Hotkey & Tooltip
==========================
*/
static void draw_card_btn( Rectangle r, const char * label, const char * hotkey, bool enabled, bool active, Vector2 mouse, const char * tooltip, const char * & outTooltip ) {
    bool hover = point_in_rect( mouse, r );
    if ( hover && tooltip ) {
        outTooltip = tooltip;
    }
    Color bg = active ? Color { 88, 126, 72, 255 } : ( !enabled ? Color { 30, 34, 40, 255 } : ( hover ? Color { 72, 86, 106, 255 } : Color { 46, 54, 66, 255 } ) );
    Color border = active ? Color { 140, 248, 120, 255 } : ( enabled ? Color { 102, 118, 138, 255 } : Color { 58, 62, 70, 255 } );
    DrawRectangleRec( r, bg );
    DrawRectangleLinesEx( r, 1.0f, border );
    DrawText( hotkey, (int) r.x + 2, (int) r.y + 2, 8, { 244, 212, 88, 255 } );
    int tw = MeasureText( label, 8 );
    DrawText( label, (int) ( r.x + ( r.width - (float) tw ) * 0.5f ), (int) r.y + 12, 8, enabled ? WHITE : GRAY );
}

/*
==========================
Draw In-Game HUD (Resource bar, Minimap, Inspector, Command Card, Network Status)
==========================
*/
void hud_draw_ingame( const HudState & hud, const SpriteBank & sprites, const SimState & sim, const LockstepSession & ls, const InputState & input, const GameCamera & cam, Vector2 mouseVirtual ) {
    const PlayerState & ps = sim.players[input.activePlayer];

    // 1. Top-left Menu button & Solo Player Switch indicator
    Rectangle menuBtn = { 4, 4, 44, 14 };
    DrawRectangleRec( menuBtn, { 24, 28, 36, 210 } );
    DrawRectangleLinesEx( menuBtn, 1.0f, { 92, 104, 120, 255 } );
    DrawText( "MENU", 11, 7, 8, LIGHTGRAY );

    if ( ls.soloMode ) {
        DrawRectangle( 52, 4, 148, 14, { 20, 24, 30, 200 } );
        DrawRectangleLines( 52, 4, 148, 14, team_color_primary( input.activePlayer ) );
        char pBuf[64];
        snprintf( pBuf, sizeof( pBuf ), "SOLO: P%d (Tab: Switch)", (int) input.activePlayer + 1 );
        DrawText( pBuf, 58, 7, 8, team_color_primary( input.activePlayer ) );
    } else {
        DrawRectangle( 52, 4, 152, 14, { 20, 24, 30, 200 } );
        DrawRectangleLines( 52, 4, 152, 14, team_color_primary( input.activePlayer ) );
        char pBuf[64];
        snprintf( pBuf, sizeof( pBuf ), "ENet P%d | RTT:%ums T:%u", (int) input.activePlayer + 1, (unsigned) lockstep_max_rtt_ms( ls ), (unsigned) ls.currentTurn );
        DrawText( pBuf, 56, 7, 8, WHITE );
    }

    // 2. Top-right Resource Bar (Minerals, Gas, Supply, Match Clock)
    DrawRectangle( 388, 3, 248, 16, { 18, 22, 28, 215 } );
    DrawRectangleLines( 388, 3, 248, 16, { 84, 98, 118, 255 } );

    // Mineral icon + value
    DrawRectangle( 394, 7, 7, 8, { 72, 206, 255, 255 } );
    char rBuf[32];
    snprintf( rBuf, sizeof( rBuf ), "%d", ps.minerals );
    DrawText( rBuf, 405, 7, 10, { 148, 232, 255, 255 } );

    // Gas icon + value
    DrawRectangle( 456, 7, 7, 8, { 72, 224, 96, 255 } );
    snprintf( rBuf, sizeof( rBuf ), "%d", ps.gas );
    DrawText( rBuf, 467, 7, 10, { 148, 248, 156, 255 } );

    // Supply
    bool supplyBlocked = ( ps.supplyUsed >= ps.supplyCap );
    snprintf( rBuf, sizeof( rBuf ), "SUP %d/%d", ps.supplyUsed, ps.supplyCap );
    DrawText( rBuf, 514, 7, 10, supplyBlocked ? Color { 255, 88, 80, 255 } : Color { 244, 216, 112, 255 } );

    // Clock
    uint32_t totalSec = sim.tick / SIM_TICK_RATE;
    snprintf( rBuf, sizeof( rBuf ), "%02u:%02u", (unsigned) ( totalSec / 60 ), (unsigned) ( totalSec % 60 ) );
    DrawText( rBuf, 598, 7, 10, LIGHTGRAY );

    // 3. Bottom Console Background (y = 268 .. 360)
    DrawRectangle( 0, VIEWPORT_H, VIRTUAL_W, HUD_H, { 26, 30, 38, 255 } );
    DrawLine( 0, VIEWPORT_H, VIRTUAL_W, VIEWPORT_H, { 112, 128, 148, 255 } );
    DrawLine( 0, VIEWPORT_H + 1, VIRTUAL_W, VIEWPORT_H + 1, { 62, 72, 86, 255 } );

    // 4. Interactive Minimap (bottom-left)
    DrawRectangleRec( MINIMAP_RECT, { 34, 52, 30, 255 } );
    const float mmScaleX = MINIMAP_RECT.width / (float) MAP_BUILD_W;
    const float mmScaleY = MINIMAP_RECT.height / (float) MAP_BUILD_H;

    for ( int32_t by = 0; by < MAP_BUILD_H; ++by ) {
        for ( int32_t bx = 0; bx < MAP_BUILD_W; ++bx ) {
            TileTerrain t = sim.map.buildTerrain[map_build_idx( bx, by )];
            if ( t == Terrain_Grass ) {
                continue;
            }
            Color c = { 68, 74, 82, 255 };
            if ( t == Terrain_Cliff )      c = { 34, 30, 28, 255 };
            else if ( t == Terrain_Stone ) c = { 104, 114, 128, 255 };
            else if ( t == Terrain_Dirt )  c = { 86, 74, 54, 255 };
            DrawRectangle( (int) ( MINIMAP_RECT.x + (float) bx * mmScaleX ), (int) ( MINIMAP_RECT.y + (float) by * mmScaleY ), 2, 2, c );
        }
    }

    // Minimap resources
    for ( uint16_t i = 0; i < sim.resourceCount; ++i ) {
        const ResourceNode & r = sim.resources[i];
        if ( !r.active ) continue;
        int mx = (int) ( MINIMAP_RECT.x + ( fx_to_float( r.pos.x ) / (float) MAP_WORLD_W ) * MINIMAP_RECT.width );
        int my = (int) ( MINIMAP_RECT.y + ( fx_to_float( r.pos.y ) / (float) MAP_WORLD_H ) * MINIMAP_RECT.height );
        DrawRectangle( mx - 1, my - 1, 2, 2, r.kind == Resource_Mineral ? Color { 72, 212, 255, 255 } : Color { 72, 240, 108, 255 } );
    }

    // Minimap entities
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        const Entity & e = sim.entities[i];
        if ( !e.alive ) continue;
        int mx = (int) ( MINIMAP_RECT.x + ( fx_to_float( e.pos.x ) / (float) MAP_WORLD_W ) * MINIMAP_RECT.width );
        int my = (int) ( MINIMAP_RECT.y + ( fx_to_float( e.pos.y ) / (float) MAP_WORLD_H ) * MINIMAP_RECT.height );
        int sz = entity_def( e.kind ).isBuilding ? 3 : 2;
        DrawRectangle( mx - sz / 2, my - sz / 2, sz, sz, team_color_primary( e.owner ) );
    }

    // Minimap camera frame
    float camRx = MINIMAP_RECT.x + ( cam.x / (float) MAP_WORLD_W ) * MINIMAP_RECT.width;
    float camRy = MINIMAP_RECT.y + ( cam.y / (float) MAP_WORLD_H ) * MINIMAP_RECT.height;
    float camRw = ( (float) VIRTUAL_W / (float) MAP_WORLD_W ) * MINIMAP_RECT.width;
    float camRh = ( (float) VIEWPORT_H / (float) MAP_WORLD_H ) * MINIMAP_RECT.height;
    DrawRectangleLinesEx( { camRx, camRy, camRw, camRh }, 1.0f, WHITE );
    DrawRectangleLinesEx( MINIMAP_RECT, 1.0f, { 112, 128, 148, 255 } );

    // 5. Center Selection Inspector (x = 96 .. 486)
    DrawRectangle( 96, VIEWPORT_H + 4, 390, HUD_H - 8, { 20, 24, 30, 255 } );
    DrawRectangleLines( 96, VIEWPORT_H + 4, 390, HUD_H - 8, { 72, 84, 100, 255 } );

    if ( input.selection.count == 1 ) {
        const Entity * e = sim_get_entity( sim, input.selection.ids[0] );
        if ( e ) {
            const EntityDef & def = entity_def( e->kind );
            // Portrait frame
            DrawRectangle( 104, VIEWPORT_H + 12, 56, 56, { 32, 38, 48, 255 } );
            DrawRectangleLines( 104, VIEWPORT_H + 12, 56, 56, team_color_primary( e->owner ) );
            const Texture2D & tex = sprites.entitySprites[e->owner % MAX_PLAYERS][e->kind];
            float pScale = 44.0f / (float) ( tex.width > tex.height ? tex.width : tex.height );
            if ( pScale > 2.5f ) pScale = 2.5f;
            float pw = (float) tex.width * pScale;
            float ph = (float) tex.height * pScale;
            DrawTexturePro( tex, { 0, 0, (float) tex.width, (float) tex.height },
                            { 132.0f - pw * 0.5f, (float) ( VIEWPORT_H + 40 ) - ph * 0.5f, pw, ph }, { 0, 0 }, 0.0f, WHITE );

            char sBuf[64];
            DrawText( def.name, 168, VIEWPORT_H + 12, 10, WHITE );
            snprintf( sBuf, sizeof( sBuf ), "HP: %d / %d", e->hp, def.maxHp );
            DrawText( sBuf, 168, VIEWPORT_H + 26, 10, { 96, 236, 112, 255 } );

            if ( !def.isBuilding ) {
                snprintf( sBuf, sizeof( sBuf ), "DMG: %d   ARM: %d   RNG: %d", def.attackDamage, def.armor, def.attackRangePx );
                DrawText( sBuf, 168, VIEWPORT_H + 40, 8, LIGHTGRAY );
                if ( e->kind == Entity_Worker && e->cargoAmount > 0 ) {
                    snprintf( sBuf, sizeof( sBuf ), "Carrying: %d %s", (int) e->cargoAmount, e->cargoKind == 1 ? "Minerals" : "Gas" );
                    DrawText( sBuf, 168, VIEWPORT_H + 54, 8, { 128, 236, 255, 255 } );
                }
            } else if ( e->underConstruction ) {
                int pct = def.buildTicks > 0 ? ( e->buildProgressTicks * 100 ) / def.buildTicks : 100;
                snprintf( sBuf, sizeof( sBuf ), "Under Construction: %d%%", pct );
                DrawText( sBuf, 168, VIEWPORT_H + 42, 10, { 244, 206, 80, 255 } );
                DrawRectangle( 168, VIEWPORT_H + 58, 160, 8, { 34, 38, 46, 255 } );
                DrawRectangle( 169, VIEWPORT_H + 59, ( 158 * pct ) / 100, 6, { 244, 198, 56, 255 } );
            } else if ( e->trainCount > 0 ) {
                const EntityDef & tDef = entity_def( e->trainQueue[0] );
                int pct = tDef.buildTicks > 0 ? ( e->trainProgressTicks * 100 ) / tDef.buildTicks : 0;
                snprintf( sBuf, sizeof( sBuf ), "Training %s (%d%%)", tDef.name, pct );
                DrawText( sBuf, 168, VIEWPORT_H + 40, 8, { 120, 218, 255, 255 } );
                DrawRectangle( 168, VIEWPORT_H + 56, 72, 8, { 34, 38, 46, 255 } );
                DrawRectangle( 169, VIEWPORT_H + 57, ( 70 * pct ) / 100, 6, { 86, 206, 255, 255 } );

                for ( uint8_t q = 0; q < e->trainCount; ++q ) {
                    Rectangle qBox = { (float) ( 246 + q * 34 ), (float) ( VIEWPORT_H + 54 ), 30, 22 };
                    DrawRectangleRec( qBox, { 42, 50, 62, 255 } );
                    DrawRectangleLinesEx( qBox, 1.0f, q == 0 ? Color { 96, 216, 255, 255 } : Color { 88, 98, 114, 255 } );
                    DrawText( entity_def( e->trainQueue[q] ).shortName, (int) qBox.x + 5, (int) qBox.y + 7, 8, WHITE );
                }
            } else if ( def.supplyProvided > 0 ) {
                snprintf( sBuf, sizeof( sBuf ), "Provides +%d Supply", def.supplyProvided );
                DrawText( sBuf, 168, VIEWPORT_H + 42, 8, { 244, 216, 112, 255 } );
            }
        }
    } else if ( input.selection.count > 1 ) {
        int shown = input.selection.count < 24 ? (int) input.selection.count : 24;
        for ( int i = 0; i < shown; ++i ) {
            const Entity * e = sim_get_entity( sim, input.selection.ids[i] );
            if ( !e ) continue;
            const EntityDef & def = entity_def( e->kind );
            int col = i % 8;
            int row = i / 8;
            Rectangle box = { (float) ( 104 + col * 44 ), (float) ( VIEWPORT_H + 10 + row * 25 ), 40, 21 };
            Color hpCol = { 64, 224, 88, 255 };
            if ( e->hp * 3 < def.maxHp ) hpCol = { 232, 64, 56, 255 };
            else if ( e->hp * 3 < def.maxHp * 2 ) hpCol = { 240, 208, 60, 255 };

            DrawRectangleRec( box, { 34, 40, 50, 255 } );
            DrawRectangleLinesEx( box, 1.0f, hpCol );
            DrawText( def.shortName, (int) box.x + 8, (int) box.y + 4, 8, hpCol );
            int barW = ( e->hp * 34 ) / ( def.maxHp > 0 ? def.maxHp : 1 );
            DrawRectangle( (int) box.x + 3, (int) box.y + 16, barW, 2, hpCol );
        }
        if ( input.selection.count > 24 ) {
            char mBuf[32];
            snprintf( mBuf, sizeof( mBuf ), "+%d more", (int) input.selection.count - 24 );
            DrawText( mBuf, 444, VIEWPORT_H + 74, 8, { 244, 216, 112, 255 } );
        }
    } else {
        DrawText( "Select units or buildings (LMB / Box Drag)", 172, VIEWPORT_H + 38, 10, { 112, 126, 142, 255 } );
    }

    // 6. 3x3 Command Card (bottom-right)
    DrawRectangle( 490, VIEWPORT_H + 4, 146, HUD_H - 8, { 20, 24, 30, 255 } );
    DrawRectangleLines( 490, VIEWPORT_H + 4, 146, HUD_H - 8, { 72, 84, 100, 255 } );

    const char * tooltip = nullptr;
    auto card_rect = []( int slot ) -> Rectangle {
        int c = slot % 3;
        int r = slot / 3;
        return { (float) ( 494 + c * 47 ), (float) ( VIEWPORT_H + 7 + r * 27 ), 44, 24 };
    };

    bool hasOwnUnits = false;
    bool hasWorker = false;
    bool hasCC = false;
    bool hasRax = false;
    bool hasFac = false;
    for ( uint16_t i = 0; i < input.selection.count; ++i ) {
        const Entity * e = sim_get_entity( sim, input.selection.ids[i] );
        if ( !e || e->owner != input.activePlayer ) continue;
        if ( entity_kind_is_unit( e->kind ) ) {
            hasOwnUnits = true;
            if ( e->kind == Entity_Worker ) hasWorker = true;
        } else if ( !e->underConstruction ) {
            if ( e->kind == Entity_CommandCenter ) hasCC = true;
            if ( e->kind == Entity_Barracks ) hasRax = true;
            if ( e->kind == Entity_Factory ) hasFac = true;
        }
    }

    if ( input.mode == InputMode_BuildMenu ) {
        draw_card_btn( card_rect( 0 ), "CC", "C", ps.minerals >= 400, false, mouseVirtual, "Command Center (400M) +10 Sup", tooltip );
        draw_card_btn( card_rect( 1 ), "SUP", "S", ps.minerals >= 100, false, mouseVirtual, "Supply Depot (100M) +8 Sup", tooltip );
        draw_card_btn( card_rect( 2 ), "REF", "R", ps.minerals >= 100, false, mouseVirtual, "Refinery (100M) on Geyser", tooltip );
        draw_card_btn( card_rect( 3 ), "RAX", "B", ps.minerals >= 150 && sim_has_prerequisite( sim, input.activePlayer, Entity_Barracks ), false, mouseVirtual, "Barracks (150M) Trains Marine", tooltip );
        draw_card_btn( card_rect( 4 ), "FAC", "F", ps.minerals >= 150 && ps.gas >= 100 && sim_has_prerequisite( sim, input.activePlayer, Entity_Factory ), false, mouseVirtual, "Factory (150M 100G) Req: Rax", tooltip );
        draw_card_btn( card_rect( 8 ), "BACK", "Esc", true, false, mouseVirtual, "Cancel Build Menu", tooltip );
    } else if ( hasOwnUnits ) {
        draw_card_btn( card_rect( 0 ), "STOP", "S", true, false, mouseVirtual, "Stop Current Orders (S)", tooltip );
        draw_card_btn( card_rect( 1 ), "HOLD", "H", true, false, mouseVirtual, "Hold Position (H)", tooltip );
        draw_card_btn( card_rect( 2 ), "PTRL", "P", true, input.mode == InputMode_Patrol, mouseVirtual, "Patrol (P + LMB)", tooltip );
        draw_card_btn( card_rect( 3 ), "ATK", "A", true, input.mode == InputMode_AttackMove, mouseVirtual, "Attack-Move (A + LMB)", tooltip );
        if ( hasWorker ) {
            draw_card_btn( card_rect( 6 ), "BLD", "B", true, false, mouseVirtual, "Build Structure (B)", tooltip );
        }
    } else {
        if ( hasCC ) {
            draw_card_btn( card_rect( 0 ), "SCV", "W", ps.minerals >= 50 && ps.supplyUsed + 1 <= ps.supplyCap, false, mouseVirtual, "Train Worker (50M, 1 Sup)", tooltip );
        }
        if ( hasRax ) {
            draw_card_btn( card_rect( 1 ), "MRN", "M", ps.minerals >= 50 && ps.supplyUsed + 1 <= ps.supplyCap, false, mouseVirtual, "Train Marine (50M, 1 Sup)", tooltip );
        }
        if ( hasFac ) {
            draw_card_btn( card_rect( 2 ), "TNK", "T", ps.minerals >= 150 && ps.gas >= 100 && ps.supplyUsed + 2 <= ps.supplyCap, false, mouseVirtual, "Train Heavy Tank (150M 100G, 2 Sup)", tooltip );
        }
    }

    if ( tooltip ) {
        int tw = MeasureText( tooltip, 8 ) + 10;
        int tx = VIRTUAL_W - tw - 6;
        int ty = VIEWPORT_H - 18;
        DrawRectangle( tx, ty, tw, 15, { 16, 20, 26, 235 } );
        DrawRectangleLines( tx, ty, tw, 15, { 128, 152, 180, 255 } );
        DrawText( tooltip, tx + 5, ty + 4, 8, { 244, 224, 132, 255 } );
    }

    // 7. Network Waiting / Desync / Victory overlays
    if ( ls.desyncDetected ) {
        DrawRectangle( 140, 26, 360, 24, { 160, 24, 24, 235 } );
        DrawRectangleLines( 140, 26, 360, 24, { 255, 112, 112, 255 } );
        char dBuf[96];
        snprintf( dBuf, sizeof( dBuf ), "DESYNC AT TURN %u! Local:%08X Remote:%08X", (unsigned) ls.desyncTurn, (unsigned) ls.desyncLocalHash, (unsigned) ls.desyncRemoteHash );
        DrawText( dBuf, 320 - MeasureText( dBuf, 10 ) / 2, 33, 10, WHITE );
    } else if ( ls.waitingForPeers ) {
        DrawRectangle( 210, 26, 220, 22, { 24, 30, 42, 220 } );
        DrawRectangleLines( 210, 26, 220, 22, { 244, 204, 72, 255 } );
        DrawText( "Waiting for remote player...", 244, 32, 10, { 244, 214, 96, 255 } );
    }

    if ( sim.winnerPlayer != -1 ) {
        DrawRectangle( 0, 0, VIRTUAL_W, VIRTUAL_H, { 10, 12, 16, 150 } );
        DrawRectangle( 190, 110, 260, 116, { 28, 34, 44, 250 } );
        DrawRectangleLines( 190, 110, 260, 116, { 236, 204, 86, 255 } );

        const char * msg = "DRAW";
        Color col = WHITE;
        if ( sim.winnerPlayer >= 0 ) {
            if ( ls.soloMode ) {
                msg = ( sim.winnerPlayer == 0 ) ? "PLAYER 1 (RED) WINS!" : "PLAYER 2 (BLUE) WINS!";
                col = team_color_primary( (uint8_t) sim.winnerPlayer );
            } else if ( sim.winnerPlayer == (int8_t) input.activePlayer ) {
                msg = "VICTORY!";
                col = { 96, 244, 128, 255 };
            } else {
                msg = "DEFEAT";
                col = { 244, 88, 80, 255 };
            }
        }
        DrawText( msg, 320 - MeasureText( msg, 20 ) / 2, 134, 20, col );
        ui_button( { 250, 186, 140, 26 }, "RETURN TO MENU", mouseVirtual );
    }

    (void) hud;
}
