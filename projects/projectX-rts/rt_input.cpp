#include "rt_input.h"

#include <cmath>
#include <cstring>

/*
==========================
==========================
*/
void camera_clamp( GameCamera & cam ) {
    float maxX = (float) ( MAP_WORLD_W - VIRTUAL_W );
    float maxY = (float) ( MAP_WORLD_H - VIEWPORT_H );
    if ( cam.x < 0.0f ) {
        cam.x = 0.0f;
    } else if ( cam.x > maxX ) {
        cam.x = maxX;
    }
    if ( cam.y < 0.0f ) {
        cam.y = 0.0f;
    } else if ( cam.y > maxY ) {
        cam.y = maxY;
    }
}

/*
==========================
==========================
*/
void camera_center_on( GameCamera & cam, float worldX, float worldY ) {
    cam.x = worldX - (float) VIRTUAL_W * 0.5f;
    cam.y = worldY - (float) VIEWPORT_H * 0.5f;
    camera_clamp( cam );
}

/*
==========================
==========================
*/
void input_init( InputState & in, uint8_t playerId ) {
    memset( &in, 0, sizeof( InputState ) );
    in.activePlayer = playerId;
    in.hoveredResource = RESOURCE_IDX_INVALID;
}

/*
==========================
==========================
*/
bool input_is_selected( const InputState & in, EntityId id ) {
    if ( !id.valid() ) {
        return false;
    }
    for ( uint16_t i = 0; i < in.selection.count; ++i ) {
        if ( in.selection.ids[i] == id ) {
            return true;
        }
    }
    return false;
}

static void selection_prune_set( SelectionSet & set, const SimState & sim ) {
    uint16_t w = 0;
    for ( uint16_t i = 0; i < set.count; ++i ) {
        if ( sim_get_entity( sim, set.ids[i] ) != nullptr ) {
            set.ids[w++] = set.ids[i];
        }
    }
    set.count = w;
}

void input_prune_selection( InputState & in, const SimState & sim ) {
    selection_prune_set( in.selection, sim );
    for ( int g = 0; g < 10; ++g ) {
        selection_prune_set( in.controlGroups[g], sim );
    }
}

static void selection_add( SelectionSet & set, EntityId id ) {
    if ( !id.valid() || set.count >= MAX_ENTITIES ) {
        return;
    }
    for ( uint16_t i = 0; i < set.count; ++i ) {
        if ( set.ids[i] == id ) {
            return;
        }
    }
    set.ids[set.count++] = id;
}

static void selection_toggle( SelectionSet & set, EntityId id ) {
    for ( uint16_t i = 0; i < set.count; ++i ) {
        if ( set.ids[i] == id ) {
            set.ids[i] = set.ids[--set.count];
            return;
        }
    }
    selection_add( set, id );
}

/*
==========================
Emit command chunked across MAX_CMD_ENTITIES so unlimited selections work over lockstep
==========================
*/
void input_emit_unit_cmd( InputState & in, LockstepSession & ls, CmdType type, int32_t targetX, int32_t targetY, EntityId targetEntity, uint16_t targetRes, uint8_t param, bool shiftQueue ) {
    if ( in.selection.count == 0 ) {
        return;
    }

    uint16_t offset = 0;
    while ( offset < in.selection.count ) {
        SimCommand cmd = {};
        cmd.type = type;
        cmd.playerId = in.activePlayer;
        cmd.flags = shiftQueue ? CMD_FLAG_QUEUE : CMD_FLAG_NONE;
        cmd.param = param;
        cmd.targetX = targetX;
        cmd.targetY = targetY;
        cmd.targetEntity = targetEntity;
        cmd.targetResourceIdx = targetRes;

        uint16_t chunk = in.selection.count - offset;
        if ( chunk > MAX_CMD_ENTITIES ) {
            chunk = MAX_CMD_ENTITIES;
        }
        cmd.entityCount = chunk;
        for ( uint16_t i = 0; i < chunk; ++i ) {
            cmd.entities[i] = in.selection.ids[offset + i];
        }

        lockstep_queue_command( ls, cmd );
        offset += chunk;

        // Build / Train / CancelTrain only need one command carrying all selected buildings/workers
        if ( type == Cmd_Build || type == Cmd_Train || type == Cmd_CancelTrain ) {
            break;
        }
    }
}

/*
==========================
==========================
*/
void input_trigger_train( InputState & in, LockstepSession & ls, EntityKind unitKind ) {
    input_emit_unit_cmd( in, ls, Cmd_Train, 0, 0, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, (uint8_t) unitKind, false );
}

void input_trigger_build_mode( InputState & in, EntityKind buildingKind ) {
    in.mode = InputMode_BuildPlace;
    in.placingKind = buildingKind;
}

void input_trigger_cancel_train( InputState & in, LockstepSession & ls, uint8_t slot ) {
    input_emit_unit_cmd( in, ls, Cmd_CancelTrain, 0, 0, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, slot, false );
}

/*
==========================
Picking helpers in world pixel space
==========================
*/
static EntityId pick_entity_at( const SimState & sim, float wx, float wy ) {
    EntityId best = ENTITY_ID_INVALID;
    float bestDistSq = 1e9f;

    // Units first (higher click priority than buildings behind them)
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        const Entity & e = sim.entities[i];
        if ( !e.alive || entity_def( e.kind ).isBuilding ) {
            continue;
        }
        float ex = fx_to_float( e.pos.x );
        float ey = fx_to_float( e.pos.y );
        float r = (float) entity_def( e.kind ).radiusPx + 5.0f;
        float dx = wx - ex;
        float dy = wy - ey;
        float dsq = dx * dx + dy * dy;
        if ( dsq <= r * r && dsq < bestDistSq ) {
            bestDistSq = dsq;
            best = { (uint16_t) i, e.gen };
        }
    }
    if ( best.valid() ) {
        return best;
    }

    // Buildings
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        const Entity & e = sim.entities[i];
        if ( !e.alive || !entity_def( e.kind ).isBuilding ) {
            continue;
        }
        const EntityDef & def = entity_def( e.kind );
        float x0 = (float) ( e.buildX * BUILD_TILE_PX );
        float y0 = (float) ( e.buildY * BUILD_TILE_PX );
        float x1 = x0 + (float) ( def.tileW * BUILD_TILE_PX );
        float y1 = y0 + (float) ( def.tileH * BUILD_TILE_PX );
        if ( wx >= x0 && wx <= x1 && wy >= y0 && wy <= y1 ) {
            return { (uint16_t) i, e.gen };
        }
    }

    return ENTITY_ID_INVALID;
}

static uint16_t pick_resource_at( const SimState & sim, float wx, float wy ) {
    for ( uint16_t i = 0; i < sim.resourceCount; ++i ) {
        const ResourceNode & r = sim.resources[i];
        if ( !r.active ) {
            continue;
        }
        float x0 = (float) ( r.buildX * BUILD_TILE_PX );
        float y0 = (float) ( r.buildY * BUILD_TILE_PX );
        float x1 = x0 + (float) ( r.tileW * BUILD_TILE_PX );
        float y1 = y0 + (float) ( r.tileH * BUILD_TILE_PX );
        if ( wx >= x0 && wx <= x1 && wy >= y0 && wy <= y1 ) {
            return i;
        }
    }
    return RESOURCE_IDX_INVALID;
}

static bool selection_has_unit_kind( const InputState & in, const SimState & sim, EntityKind kind ) {
    for ( uint16_t i = 0; i < in.selection.count; ++i ) {
        const Entity * e = sim_get_entity( sim, in.selection.ids[i] );
        if ( e && e->owner == in.activePlayer && e->kind == kind ) {
            return true;
        }
    }
    return false;
}

static bool selection_is_own_units( const InputState & in, const SimState & sim ) {
    for ( uint16_t i = 0; i < in.selection.count; ++i ) {
        const Entity * e = sim_get_entity( sim, in.selection.ids[i] );
        if ( e && e->owner == in.activePlayer && entity_kind_is_unit( e->kind ) ) {
            return true;
        }
    }
    return false;
}

static bool selection_is_own_buildings( const InputState & in, const SimState & sim ) {
    for ( uint16_t i = 0; i < in.selection.count; ++i ) {
        const Entity * e = sim_get_entity( sim, in.selection.ids[i] );
        if ( e && e->owner == in.activePlayer && entity_kind_is_building( e->kind ) ) {
            return true;
        }
    }
    return false;
}

/*
==========================
==========================
*/
void input_update( InputState & in, GameCamera & cam, const SimState & sim, LockstepSession & ls, Vector2 mouseVirtual, float dt, bool hudConsumedMouse ) {
    input_prune_selection( in, sim );

    if ( in.groundPing.active ) {
        in.groundPing.timer -= dt;
        if ( in.groundPing.timer <= 0.0f ) {
            in.groundPing.active = false;
        }
    }

    // Solo sandbox: Tab switches active controlled player between P1 and P2
    if ( ls.soloMode && IsKeyPressed( KEY_TAB ) ) {
        in.activePlayer = (uint8_t) ( ( in.activePlayer + 1 ) % sim.playerCount );
        in.selection.count = 0;
        in.mode = InputMode_Normal;
        camera_center_on( cam, fx_to_float( sim.players[in.activePlayer].startPos.x ), fx_to_float( sim.players[in.activePlayer].startPos.y ) );
    }

    // Camera scrolling (Arrow keys / WASD when not conflicting? Use Arrow keys + middle-drag + edge scroll!)
    // Note: Keep A/S/H/P/B/W/M/T/C/R/F free for Brood War hotkeys! Arrow keys + Middle Mouse + Edge Scroll move camera cleanly!
    const float camSpeed = 380.0f;
    if ( IsKeyDown( KEY_LEFT ) ) {
        cam.x -= camSpeed * dt;
    }
    if ( IsKeyDown( KEY_RIGHT ) ) {
        cam.x += camSpeed * dt;
    }
    if ( IsKeyDown( KEY_UP ) ) {
        cam.y -= camSpeed * dt;
    }
    if ( IsKeyDown( KEY_DOWN ) ) {
        cam.y += camSpeed * dt;
    }

    // Gentle edge scroll when mouse is inside window near borders
    if ( IsCursorOnScreen() && !in.draggingBox && !in.panningMiddle ) {
        const float edgeMargin = 6.0f;
        if ( mouseVirtual.x >= 0.0f && mouseVirtual.x <= (float) VIRTUAL_W &&
             mouseVirtual.y >= 0.0f && mouseVirtual.y <= (float) VIRTUAL_H ) {
            if ( mouseVirtual.x < edgeMargin ) {
                cam.x -= camSpeed * dt;
            } else if ( mouseVirtual.x > (float) VIRTUAL_W - edgeMargin ) {
                cam.x += camSpeed * dt;
            }
            if ( mouseVirtual.y < edgeMargin ) {
                cam.y -= camSpeed * dt;
            } else if ( mouseVirtual.y > (float) VIRTUAL_H - edgeMargin ) {
                cam.y += camSpeed * dt;
            }
        }
    }

    // Middle mouse drag pan
    if ( IsMouseButtonPressed( MOUSE_BUTTON_MIDDLE ) ) {
        in.panningMiddle = true;
        in.panLastVirtual = mouseVirtual;
    }
    if ( IsMouseButtonReleased( MOUSE_BUTTON_MIDDLE ) ) {
        in.panningMiddle = false;
    }
    if ( in.panningMiddle ) {
        cam.x -= ( mouseVirtual.x - in.panLastVirtual.x ) * 1.3f;
        cam.y -= ( mouseVirtual.y - in.panLastVirtual.y ) * 1.3f;
        in.panLastVirtual = mouseVirtual;
    }

    // Spacebar centers camera on active player's Command Center (or startPos)
    if ( IsKeyPressed( KEY_SPACE ) ) {
        FixVec2 focus = sim.players[in.activePlayer].startPos;
        for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
            const Entity & e = sim.entities[i];
            if ( e.alive && e.owner == in.activePlayer && e.kind == Entity_CommandCenter ) {
                focus = e.pos;
                break;
            }
        }
        camera_center_on( cam, fx_to_float( focus.x ), fx_to_float( focus.y ) );
    }

    camera_clamp( cam );

    bool shiftDown = IsKeyDown( KEY_LEFT_SHIFT ) || IsKeyDown( KEY_RIGHT_SHIFT );
    bool ctrlDown = IsKeyDown( KEY_LEFT_CONTROL ) || IsKeyDown( KEY_RIGHT_CONTROL );

    // Control groups 1..9 and 0
    for ( int g = 0; g < 10; ++g ) {
        int key = ( g == 0 ) ? KEY_ZERO : ( KEY_ONE + g - 1 );
        if ( IsKeyPressed( key ) ) {
            if ( ctrlDown ) {
                in.controlGroups[g] = in.selection;
            } else if ( shiftDown ) {
                for ( uint16_t i = 0; i < in.selection.count; ++i ) {
                    selection_add( in.controlGroups[g], in.selection.ids[i] );
                }
            } else if ( in.controlGroups[g].count > 0 ) {
                in.selection = in.controlGroups[g];
                in.mode = InputMode_Normal;
                double now = GetTime();
                if ( now - in.lastGroupTapTime[g] < 0.35 ) {
                    // Double-tap centers camera on control group centroid
                    float cx = 0.0f, cy = 0.0f;
                    int cnt = 0;
                    for ( uint16_t i = 0; i < in.selection.count; ++i ) {
                        const Entity * e = sim_get_entity( sim, in.selection.ids[i] );
                        if ( e ) {
                            cx += fx_to_float( e->pos.x );
                            cy += fx_to_float( e->pos.y );
                            cnt++;
                        }
                    }
                    if ( cnt > 0 ) {
                        camera_center_on( cam, cx / (float) cnt, cy / (float) cnt );
                    }
                }
                in.lastGroupTapTime[g] = now;
            }
        }
    }

    // Cancel modal states on Escape
    if ( IsKeyPressed( KEY_ESCAPE ) ) {
        in.mode = InputMode_Normal;
        in.draggingBox = false;
    }

    // Keyboard hotkeys for selected units / buildings
    bool hasOwnUnits = selection_is_own_units( in, sim );
    bool hasOwnBuildings = selection_is_own_buildings( in, sim );
    bool hasWorker = selection_has_unit_kind( in, sim, Entity_Worker );

    if ( in.mode == InputMode_BuildMenu ) {
        if ( IsKeyPressed( KEY_C ) ) {
            input_trigger_build_mode( in, Entity_CommandCenter );
        } else if ( IsKeyPressed( KEY_S ) ) {
            input_trigger_build_mode( in, Entity_SupplyDepot );
        } else if ( IsKeyPressed( KEY_R ) ) {
            input_trigger_build_mode( in, Entity_Refinery );
        } else if ( IsKeyPressed( KEY_B ) ) {
            input_trigger_build_mode( in, Entity_Barracks );
        } else if ( IsKeyPressed( KEY_F ) ) {
            input_trigger_build_mode( in, Entity_Factory );
        }
    } else if ( hasOwnUnits ) {
        if ( IsKeyPressed( KEY_A ) ) {
            in.mode = InputMode_AttackMove;
        } else if ( IsKeyPressed( KEY_P ) ) {
            in.mode = InputMode_Patrol;
        } else if ( IsKeyPressed( KEY_H ) ) {
            input_emit_unit_cmd( in, ls, Cmd_HoldPosition, 0, 0, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, 0, false );
            in.mode = InputMode_Normal;
        } else if ( IsKeyPressed( KEY_S ) ) {
            input_emit_unit_cmd( in, ls, Cmd_Stop, 0, 0, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, 0, false );
            in.mode = InputMode_Normal;
        } else if ( hasWorker && IsKeyPressed( KEY_B ) ) {
            in.mode = InputMode_BuildMenu;
        }
    } else if ( hasOwnBuildings ) {
        if ( IsKeyPressed( KEY_W ) && selection_has_unit_kind( in, sim, Entity_CommandCenter ) ) {
            input_trigger_train( in, ls, Entity_Worker );
        } else if ( IsKeyPressed( KEY_M ) && selection_has_unit_kind( in, sim, Entity_Barracks ) ) {
            input_trigger_train( in, ls, Entity_Marine );
        } else if ( IsKeyPressed( KEY_T ) && selection_has_unit_kind( in, sim, Entity_Factory ) ) {
            input_trigger_train( in, ls, Entity_Tank );
        }
    }

    // World mouse coordinates
    float worldX = mouseVirtual.x + cam.x;
    float worldY = mouseVirtual.y + cam.y;
    bool inWorldViewport = !hudConsumedMouse && mouseVirtual.y < (float) VIEWPORT_H && mouseVirtual.y >= 0.0f &&
                           mouseVirtual.x >= 0.0f && mouseVirtual.x <= (float) VIRTUAL_W;

    in.hoveredEntity = inWorldViewport ? pick_entity_at( sim, worldX, worldY ) : ENTITY_ID_INVALID;
    in.hoveredResource = ( inWorldViewport && !in.hoveredEntity.valid() ) ? pick_resource_at( sim, worldX, worldY ) : RESOURCE_IDX_INVALID;

    // Right-click cancels modal command mode, or issues smart context orders
    if ( IsMouseButtonPressed( MOUSE_BUTTON_RIGHT ) && inWorldViewport ) {
        if ( in.mode != InputMode_Normal ) {
            in.mode = InputMode_Normal;
        } else if ( hasOwnUnits ) {
            const Entity * targetEnt = sim_get_entity( sim, in.hoveredEntity );
            if ( targetEnt && targetEnt->owner != in.activePlayer ) {
                input_emit_unit_cmd( in, ls, Cmd_AttackTarget, fx_from_float( worldX ).raw, fx_from_float( worldY ).raw, in.hoveredEntity, RESOURCE_IDX_INVALID, 0, shiftDown );
                in.groundPing = { true, true, worldX, worldY, 0.35f };
            } else if ( hasWorker && targetEnt && targetEnt->owner == in.activePlayer &&
                        ( targetEnt->underConstruction || targetEnt->kind == Entity_Refinery ) ) {
                input_emit_unit_cmd( in, ls, Cmd_Harvest, fx_from_float( worldX ).raw, fx_from_float( worldY ).raw, in.hoveredEntity, RESOURCE_IDX_INVALID, 0, shiftDown );
                in.groundPing = { true, false, worldX, worldY, 0.35f };
            } else if ( hasWorker && in.hoveredResource != RESOURCE_IDX_INVALID ) {
                input_emit_unit_cmd( in, ls, Cmd_Harvest, fx_from_float( worldX ).raw, fx_from_float( worldY ).raw, ENTITY_ID_INVALID, in.hoveredResource, 0, shiftDown );
                in.groundPing = { true, false, worldX, worldY, 0.35f };
            } else {
                input_emit_unit_cmd( in, ls, Cmd_Move, fx_from_float( worldX ).raw, fx_from_float( worldY ).raw, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, 0, shiftDown );
                in.groundPing = { true, false, worldX, worldY, 0.35f };
            }
        } else if ( hasOwnBuildings ) {
            input_emit_unit_cmd( in, ls, Cmd_SetRally, fx_from_float( worldX ).raw, fx_from_float( worldY ).raw, in.hoveredEntity, in.hoveredResource, 0, false );
            in.groundPing = { true, false, worldX, worldY, 0.35f };
        }
    }

    // Left-click: execute modal order OR start selection / box drag
    if ( IsMouseButtonPressed( MOUSE_BUTTON_LEFT ) && inWorldViewport ) {
        if ( in.mode == InputMode_AttackMove ) {
            const Entity * targetEnt = sim_get_entity( sim, in.hoveredEntity );
            if ( targetEnt && targetEnt->owner != in.activePlayer ) {
                input_emit_unit_cmd( in, ls, Cmd_AttackTarget, fx_from_float( worldX ).raw, fx_from_float( worldY ).raw, in.hoveredEntity, RESOURCE_IDX_INVALID, 0, shiftDown );
            } else {
                input_emit_unit_cmd( in, ls, Cmd_AttackMove, fx_from_float( worldX ).raw, fx_from_float( worldY ).raw, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, 0, shiftDown );
            }
            in.groundPing = { true, true, worldX, worldY, 0.35f };
            in.mode = InputMode_Normal;
        } else if ( in.mode == InputMode_Patrol ) {
            input_emit_unit_cmd( in, ls, Cmd_Patrol, fx_from_float( worldX ).raw, fx_from_float( worldY ).raw, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, 0, shiftDown );
            in.groundPing = { true, false, worldX, worldY, 0.35f };
            in.mode = InputMode_Normal;
        } else if ( in.mode == InputMode_BuildPlace ) {
            const EntityDef & bDef = entity_def( in.placingKind );
            int32_t bx = (int32_t) floorf( worldX / (float) BUILD_TILE_PX ) - (int32_t) bDef.tileW / 2;
            int32_t by = (int32_t) floorf( worldY / (float) BUILD_TILE_PX ) - (int32_t) bDef.tileH / 2;
            if ( sim_can_place_building( sim, in.activePlayer, in.placingKind, bx, by ) ) {
                input_emit_unit_cmd( in, ls, Cmd_Build, bx, by, ENTITY_ID_INVALID, RESOURCE_IDX_INVALID, (uint8_t) in.placingKind, shiftDown );
                if ( !shiftDown ) {
                    in.mode = InputMode_Normal;
                }
            }
        } else {
            in.draggingBox = true;
            in.dragStartVirtual = mouseVirtual;
            in.dragCurVirtual = mouseVirtual;
        }
    }

    if ( in.draggingBox ) {
        in.dragCurVirtual = mouseVirtual;
        if ( in.dragCurVirtual.y > (float) VIEWPORT_H ) {
            in.dragCurVirtual.y = (float) VIEWPORT_H;
        }

        if ( IsMouseButtonReleased( MOUSE_BUTTON_LEFT ) ) {
            in.draggingBox = false;
            float dx = fabsf( in.dragCurVirtual.x - in.dragStartVirtual.x );
            float dy = fabsf( in.dragCurVirtual.y - in.dragStartVirtual.y );

            if ( dx < 4.0f && dy < 4.0f ) {
                // Single click or double-click selection
                EntityId clicked = pick_entity_at( sim, worldX, worldY );
                double now = GetTime();
                bool isDoubleClick = clicked.valid() && clicked == in.lastClickEntity && ( now - in.lastClickTime < 0.35 );
                in.lastClickTime = now;
                in.lastClickEntity = clicked;

                if ( clicked.valid() ) {
                    const Entity * ce = sim_get_entity( sim, clicked );
                    if ( isDoubleClick && ce && ce->owner == in.activePlayer && entity_kind_is_unit( ce->kind ) ) {
                        // Select all onscreen friendly units of the same kind
                        if ( !shiftDown ) {
                            in.selection.count = 0;
                        }
                        for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
                            const Entity & u = sim.entities[i];
                            if ( !u.alive || u.owner != in.activePlayer || u.kind != ce->kind ) {
                                continue;
                            }
                            float ux = fx_to_float( u.pos.x ) - cam.x;
                            float uy = fx_to_float( u.pos.y ) - cam.y;
                            if ( ux >= 0.0f && ux <= (float) VIRTUAL_W && uy >= 0.0f && uy <= (float) VIEWPORT_H ) {
                                selection_add( in.selection, { (uint16_t) i, u.gen } );
                            }
                        }
                    } else if ( shiftDown && ce && ce->owner == in.activePlayer ) {
                        selection_toggle( in.selection, clicked );
                    } else {
                        in.selection.count = 0;
                        selection_add( in.selection, clicked );
                    }
                } else if ( !shiftDown ) {
                    in.selection.count = 0;
                }
            } else {
                // Box drag selection (unlimited units, prioritized over buildings; MBS supported if only buildings boxed)
                float x0 = fminf( in.dragStartVirtual.x, in.dragCurVirtual.x ) + cam.x;
                float x1 = fmaxf( in.dragStartVirtual.x, in.dragCurVirtual.x ) + cam.x;
                float y0 = fminf( in.dragStartVirtual.y, in.dragCurVirtual.y ) + cam.y;
                float y1 = fmaxf( in.dragStartVirtual.y, in.dragCurVirtual.y ) + cam.y;

                if ( !shiftDown ) {
                    in.selection.count = 0;
                }

                bool foundAnyUnit = false;
                for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
                    const Entity & e = sim.entities[i];
                    if ( !e.alive || e.owner != in.activePlayer || !entity_kind_is_unit( e.kind ) ) {
                        continue;
                    }
                    float ex = fx_to_float( e.pos.x );
                    float ey = fx_to_float( e.pos.y );
                    if ( ex >= x0 && ex <= x1 && ey >= y0 && ey <= y1 ) {
                        selection_add( in.selection, { (uint16_t) i, e.gen } );
                        foundAnyUnit = true;
                    }
                }

                if ( !foundAnyUnit && in.selection.count == 0 ) {
                    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
                        const Entity & e = sim.entities[i];
                        if ( !e.alive || e.owner != in.activePlayer || !entity_kind_is_building( e.kind ) ) {
                            continue;
                        }
                        float ex = fx_to_float( e.pos.x );
                        float ey = fx_to_float( e.pos.y );
                        if ( ex >= x0 && ex <= x1 && ey >= y0 && ey <= y1 ) {
                            selection_add( in.selection, { (uint16_t) i, e.gen } );
                        }
                    }
                }
            }
            in.mode = InputMode_Normal;
        }
    }
}
