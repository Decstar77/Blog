#include "rt_render.h"

#include <cmath>
#include <cstring>

static constexpr float FACING8_DX[8] = { 1.0f, 0.707f, 0.0f, -0.707f, -1.0f, -0.707f, 0.0f, 0.707f };
static constexpr float FACING8_DY[8] = { 0.0f, 0.707f, 1.0f, 0.707f, 0.0f, -0.707f, -1.0f, -0.707f };

/*
==========================
==========================
*/
void render_init( RenderContext & rc ) {
    memset( &rc, 0, sizeof( RenderContext ) );
    rc.canvas = LoadRenderTexture( VIRTUAL_W, VIRTUAL_H );
    SetTextureFilter( rc.canvas.texture, TEXTURE_FILTER_POINT );
    sprites_init( rc.sprites );
}

/*
==========================
==========================
*/
void render_shutdown( RenderContext & rc ) {
    sprites_shutdown( rc.sprites );
    UnloadRenderTexture( rc.canvas );
}

/*
==========================
Aspect-preserving letterboxed viewport rect inside the OS window
==========================
*/
Rectangle render_get_present_rect() {
    float sw = (float) GetScreenWidth();
    float sh = (float) GetScreenHeight();
    float scaleX = sw / (float) VIRTUAL_W;
    float scaleY = sh / (float) VIRTUAL_H;
    float scale = scaleX < scaleY ? scaleX : scaleY;
    if ( scale < 1.0f ) {
        scale = 1.0f;
    }
    float dstW = (float) VIRTUAL_W * scale;
    float dstH = (float) VIRTUAL_H * scale;
    float dstX = floorf( ( sw - dstW ) * 0.5f );
    float dstY = floorf( ( sh - dstH ) * 0.5f );
    return { dstX, dstY, dstW, dstH };
}

/*
==========================
==========================
*/
Vector2 render_screen_to_virtual( Vector2 screenPos ) {
    Rectangle dst = render_get_present_rect();
    float vx = ( screenPos.x - dst.x ) * ( (float) VIRTUAL_W / dst.width );
    float vy = ( screenPos.y - dst.y ) * ( (float) VIRTUAL_H / dst.height );
    return { vx, vy };
}

/*
==========================
==========================
*/
static void spawn_vfx_burst( RenderContext & rc, float x, float y, bool explosion, uint32_t seed ) {
    int count = explosion ? 10 : 4;
    for ( int c = 0; c < count; ++c ) {
        for ( int i = 0; i < MAX_VFX_PARTICLES; ++i ) {
            if ( !rc.particles[i].active ) {
                VfxParticle & p = rc.particles[i];
                uint32_t h = ( seed * 2654435761u ) ^ (uint32_t) ( c * 747796405u + i * 2891336453u );
                float ang = (float) ( h & 1023u ) * ( 6.283185f / 1024.0f );
                float spd = explosion ? ( 24.0f + (float) ( ( h >> 10 ) & 63u ) ) : ( 14.0f + (float) ( ( h >> 10 ) & 31u ) );
                p.active = true;
                p.isExplosion = explosion;
                p.x = x;
                p.y = y;
                p.vx = cosf( ang ) * spd;
                p.vy = sinf( ang ) * spd;
                p.maxLife = explosion ? 0.36f : 0.16f;
                p.life = p.maxLife;
                p.color = explosion
                    ? ( ( c & 1 ) ? Color { 255, 168, 48, 255 } : Color { 255, 232, 128, 255 } )
                    : Color { 255, 240, 148, 255 };
                break;
            }
        }
    }
}

void render_update_vfx( RenderContext & rc, const SimState & sim, float dt ) {
    if ( sim.eventWriteIdx < rc.lastConsumedEventIdx ) {
        rc.lastConsumedEventIdx = sim.eventWriteIdx;
    }
    if ( sim.eventWriteIdx - rc.lastConsumedEventIdx > MAX_SIM_EVENTS ) {
        rc.lastConsumedEventIdx = sim.eventWriteIdx - MAX_SIM_EVENTS;
    }

    while ( rc.lastConsumedEventIdx < sim.eventWriteIdx ) {
        const SimEvent & ev = sim.events[rc.lastConsumedEventIdx % MAX_SIM_EVENTS];
        float ex = fx_to_float( ev.pos.x );
        float ey = fx_to_float( ev.pos.y );
        if ( ev.kind == SimEvent_HitSpark ) {
            spawn_vfx_burst( rc, ex, ey, false, rc.lastConsumedEventIdx );
        } else if ( ev.kind == SimEvent_Explosion ) {
            spawn_vfx_burst( rc, ex, ey, true, rc.lastConsumedEventIdx );
        }
        rc.lastConsumedEventIdx++;
    }

    for ( int i = 0; i < MAX_VFX_PARTICLES; ++i ) {
        VfxParticle & p = rc.particles[i];
        if ( !p.active ) {
            continue;
        }
        p.life -= dt;
        if ( p.life <= 0.0f ) {
            p.active = false;
            continue;
        }
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.vx *= 0.92f;
        p.vy *= 0.92f;
    }
}

/*
==========================
==========================
*/
struct SortEntry {
    int16_t index;
    float   sortY;
    float   drawX;
    float   drawY;
};

static void draw_health_bar( int cx, int y, int width, int hp, int maxHp ) {
    if ( maxHp <= 0 ) {
        return;
    }
    int x = cx - width / 2;
    DrawRectangle( x - 1, y - 1, width + 2, 4, { 12, 14, 18, 220 } );
    int fill = ( hp * width ) / maxHp;
    if ( fill < 1 && hp > 0 ) {
        fill = 1;
    }
    Color col = { 56, 224, 76, 255 };
    if ( hp * 3 < maxHp ) {
        col = { 232, 56, 48, 255 };
    } else if ( hp * 3 < maxHp * 2 ) {
        col = { 236, 204, 48, 255 };
    }
    DrawRectangle( x, y, fill, 2, col );
}

/*
==========================
Render the game world to the 640x360 virtual framebuffer (clipped above HUD)
==========================
*/
void render_world( const RenderContext & rc, const SimState & sim, const InputState & input, const GameCamera & cam, float interpAlpha, Vector2 mouseVirtual ) {
    BeginScissorMode( 0, 0, VIRTUAL_W, VIEWPORT_H );
    ClearBackground( { 24, 28, 22, 255 } );

    int32_t minBx = (int32_t) floorf( cam.x / (float) BUILD_TILE_PX ) - 1;
    int32_t minBy = (int32_t) floorf( cam.y / (float) BUILD_TILE_PX ) - 1;
    int32_t maxBx = (int32_t) floorf( ( cam.x + (float) VIRTUAL_W ) / (float) BUILD_TILE_PX ) + 1;
    int32_t maxBy = (int32_t) floorf( ( cam.y + (float) VIEWPORT_H ) / (float) BUILD_TILE_PX ) + 1;
    if ( minBx < 0 ) {
        minBx = 0;
    }
    if ( minBy < 0 ) {
        minBy = 0;
    }
    if ( maxBx >= MAP_BUILD_W ) {
        maxBx = MAP_BUILD_W - 1;
    }
    if ( maxBy >= MAP_BUILD_H ) {
        maxBy = MAP_BUILD_H - 1;
    }

    // 1. Frustum-culled terrain tiles
    for ( int32_t by = minBy; by <= maxBy; ++by ) {
        for ( int32_t bx = minBx; bx <= maxBx; ++bx ) {
            int32_t idx = map_build_idx( bx, by );
            TileTerrain t = sim.map.buildTerrain[idx];
            uint8_t v = sim.map.buildVariant[idx] & 3u;
            const Texture2D * tex = &rc.sprites.terrainGrass[v];
            if ( t == Terrain_Dirt ) {
                tex = &rc.sprites.terrainDirt[v];
            } else if ( t == Terrain_Metal ) {
                tex = &rc.sprites.terrainMetal[v];
            } else if ( t == Terrain_Cliff ) {
                tex = &rc.sprites.terrainCliff[v];
            }
            int dx = (int) floorf( (float) ( bx * BUILD_TILE_PX ) - cam.x );
            int dy = (int) floorf( (float) ( by * BUILD_TILE_PX ) - cam.y );
            DrawTexture( *tex, dx, dy, WHITE );
        }
    }

    // 2. Resource nodes (Mineral crystals & Vespene geysers)
    for ( uint16_t i = 0; i < sim.resourceCount; ++i ) {
        const ResourceNode & r = sim.resources[i];
        if ( !r.active ) {
            continue;
        }
        int sx = (int) floorf( (float) ( r.buildX * BUILD_TILE_PX ) - cam.x );
        int sy = (int) floorf( (float) ( r.buildY * BUILD_TILE_PX ) - cam.y );
        if ( sx > VIRTUAL_W + 128 || sy > VIEWPORT_H + 64 || sx < -128 || sy < -64 ) {
            continue;
        }
        if ( r.kind == Resource_Mineral ) {
            int stage = ( r.amount > 1000 ) ? 0 : ( r.amount > 450 ? 1 : 2 );
            DrawTexture( rc.sprites.mineral[stage], sx, sy, WHITE );
            if ( input.hoveredResource == i ) {
                DrawRectangleLines( sx, sy, r.tileW * BUILD_TILE_PX, r.tileH * BUILD_TILE_PX, { 120, 240, 255, 220 } );
            }
        } else {
            // Only draw bare geyser if no Refinery sits on top
            if ( !r.refineryId.valid() || sim_get_entity( sim, r.refineryId ) == nullptr ) {
                DrawTexture( rc.sprites.geyser, sx, sy, WHITE );
                // Animated green gas wisp
                int puffY = sy + 20 - (int) ( ( sim.tick * 2 + i * 7 ) % 16 );
                DrawCircle( sx + 64 + ( ( (int) sim.tick / 4 + i ) % 5 ) - 2, puffY, 4.0f, { 104, 244, 118, 120 } );
                if ( input.hoveredResource == i ) {
                    DrawRectangleLines( sx, sy, r.tileW * BUILD_TILE_PX, r.tileH * BUILD_TILE_PX, { 112, 248, 120, 220 } );
                }
            }
        }
    }

    // 3. Ground overlays: Rally lines, Shift-queued waypoints, Selection ellipses
    for ( uint16_t s = 0; s < input.selection.count; ++s ) {
        const Entity * e = sim_get_entity( sim, input.selection.ids[s] );
        if ( !e ) {
            continue;
        }
        float ex = fx_to_float( e->prevPos.x ) + ( fx_to_float( e->pos.x ) - fx_to_float( e->prevPos.x ) ) * interpAlpha - cam.x;
        float ey = fx_to_float( e->prevPos.y ) + ( fx_to_float( e->pos.y ) - fx_to_float( e->prevPos.y ) ) * interpAlpha - cam.y;

        if ( entity_def( e->kind ).isBuilding && e->owner == input.activePlayer && !e->underConstruction ) {
            float rx = fx_to_float( e->rallyPos.x ) - cam.x;
            float ry = fx_to_float( e->rallyPos.y ) - cam.y;
            DrawLine( (int) ex, (int) ey, (int) rx, (int) ry, { 240, 224, 72, 180 } );
            DrawRectangle( (int) rx - 1, (int) ry - 8, 2, 9, { 240, 224, 72, 240 } );
            DrawTriangle( { rx + 1, ry - 8 }, { rx + 1, ry - 3 }, { rx + 7, ry - 5 }, { 240, 224, 72, 240 } );
        } else if ( entity_kind_is_unit( e->kind ) && e->owner == input.activePlayer && e->orderCount > 0 ) {
            // Draw order waypoint chain when holding Shift or multiple orders queued
            if ( e->orderCount > 1 || IsKeyDown( KEY_LEFT_SHIFT ) || IsKeyDown( KEY_RIGHT_SHIFT ) ) {
                float px = ex;
                float py = ey;
                for ( uint8_t o = 0; o < e->orderCount; ++o ) {
                    const UnitOrder & ord = e->orders[o];
                    float tx = fx_to_float( ord.targetPos.x ) - cam.x;
                    float ty = fx_to_float( ord.targetPos.y ) - cam.y;
                    Color lcol = ( ord.type == Order_AttackMove || ord.type == Order_AttackTarget )
                        ? Color { 240, 72, 72, 170 }
                        : Color { 72, 236, 128, 170 };
                    DrawLine( (int) px, (int) py, (int) tx, (int) ty, lcol );
                    DrawCircleLines( (int) tx, (int) ty, 3.0f, lcol );
                    px = tx;
                    py = ty;
                }
            }
        }
    }

    // Animated right-click ground ping
    if ( input.groundPing.active ) {
        float px = input.groundPing.x - cam.x;
        float py = input.groundPing.y - cam.y;
        float rad = 2.0f + ( input.groundPing.timer / 0.35f ) * 10.0f;
        Color pcol = input.groundPing.isAttack ? Color { 255, 68, 68, 230 } : Color { 76, 248, 112, 230 };
        DrawEllipseLines( (int) px, (int) py, rad, rad * 0.6f, pcol );
    }

    // 4. Collect & Y-sort visible entities
    SortEntry sorted[MAX_ENTITIES];
    int32_t sortCount = 0;
    for ( int32_t i = 0; i < MAX_ENTITIES; ++i ) {
        const Entity & e = sim.entities[i];
        if ( !e.alive ) {
            continue;
        }
        float wx = fx_to_float( e.prevPos.x ) + ( fx_to_float( e.pos.x ) - fx_to_float( e.prevPos.x ) ) * interpAlpha;
        float wy = fx_to_float( e.prevPos.y ) + ( fx_to_float( e.pos.y ) - fx_to_float( e.prevPos.y ) ) * interpAlpha;
        float sx = wx - cam.x;
        float sy = wy - cam.y;
        if ( sx < -160.0f || sx > (float) VIRTUAL_W + 160.0f || sy < -160.0f || sy > (float) VIEWPORT_H + 160.0f ) {
            continue;
        }
        const EntityDef & def = entity_def( e.kind );
        float footY = def.isBuilding ? ( sy + (float) ( def.tileH * BUILD_TILE_PX ) * 0.5f ) : ( sy + (float) def.radiusPx );
        sorted[sortCount++] = { (int16_t) i, footY, floorf( sx + 0.5f ), floorf( sy + 0.5f ) };
    }

    // Insertion sort by footY (nearly sorted every frame, fast and zero allocations)
    for ( int32_t i = 1; i < sortCount; ++i ) {
        SortEntry key = sorted[i];
        int32_t j = i - 1;
        while ( j >= 0 && sorted[j].sortY > key.sortY ) {
            sorted[j + 1] = sorted[j];
            j--;
        }
        sorted[j + 1] = key;
    }

    // 5. Draw entities
    for ( int32_t s = 0; s < sortCount; ++s ) {
        const SortEntry & se = sorted[s];
        const Entity & e = sim.entities[se.index];
        const EntityDef & def = entity_def( e.kind );
        EntityId eid = { (uint16_t) se.index, e.gen };
        bool selected = input_is_selected( input, eid );
        bool hovered = ( input.hoveredEntity == eid );

        int cx = (int) se.drawX;
        int cy = (int) se.drawY;
        const Texture2D & tex = rc.sprites.entitySprites[e.owner % MAX_PLAYERS][e.kind];

        if ( def.isBuilding ) {
            int w = (int) def.tileW * BUILD_TILE_PX;
            int h = (int) def.tileH * BUILD_TILE_PX;
            int x0 = cx - w / 2;
            int y0 = cy - h / 2;

            if ( selected ) {
                Color selCol = ( e.owner == input.activePlayer ) ? Color { 64, 240, 88, 255 } : Color { 240, 64, 64, 255 };
                DrawRectangleLines( x0 - 1, y0 - 1, w + 2, h + 2, selCol );
            } else if ( hovered ) {
                DrawRectangleLines( x0, y0, w, h, { 220, 220, 220, 160 } );
            }

            if ( e.underConstruction ) {
                // Draw rising portion of building + construction scaffolding
                float pct = def.buildTicks > 0 ? ( (float) e.buildProgressTicks / (float) def.buildTicks ) : 1.0f;
                int builtH = (int) ( (float) h * pct );
                if ( builtH > 0 ) {
                    Rectangle src = { 0.0f, (float) ( h - builtH ), (float) w, (float) builtH };
                    Rectangle dst = { (float) x0, (float) ( y0 + h - builtH ), (float) w, (float) builtH };
                    DrawTexturePro( tex, src, dst, { 0, 0 }, 0.0f, { 220, 220, 220, 230 } );
                }
                for ( int ty = 0; ty < (int) def.tileH; ++ty ) {
                    for ( int tx = 0; tx < (int) def.tileW; ++tx ) {
                        DrawTexture( rc.sprites.scaffoldTile, x0 + tx * BUILD_TILE_PX, y0 + ty * BUILD_TILE_PX, WHITE );
                    }
                }
                // Construction progress bar
                DrawRectangle( x0 + 6, y0 + h - 8, w - 12, 4, { 16, 18, 22, 220 } );
                DrawRectangle( x0 + 7, y0 + h - 7, (int) ( (float) ( w - 14 ) * pct ), 2, { 244, 198, 56, 255 } );
            } else {
                DrawTexture( tex, x0, y0, WHITE );
                // Active training indicator bar on building roof
                if ( e.trainCount > 0 && e.owner == input.activePlayer ) {
                    int32_t total = entity_def( e.trainQueue[0] ).buildTicks;
                    float pct = total > 0 ? ( (float) e.trainProgressTicks / (float) total ) : 0.0f;
                    DrawRectangle( x0 + 8, y0 + h - 7, w - 16, 3, { 16, 18, 22, 220 } );
                    DrawRectangle( x0 + 9, y0 + h - 6, (int) ( (float) ( w - 18 ) * pct ), 1, { 88, 212, 255, 255 } );
                }
            }

            if ( selected || hovered || e.hp < def.maxHp ) {
                draw_health_bar( cx, y0 - 5, w - 12, e.hp, def.maxHp );
            }
        } else {
            // Unit shadow & selection ellipse
            int r = def.radiusPx;
            DrawEllipse( cx, cy + r - 2, (float) ( r + 1 ), (float) ( r * 0.55f ), { 14, 16, 18, 130 } );
            if ( selected ) {
                Color selCol = ( e.owner == input.activePlayer ) ? Color { 64, 240, 88, 255 } : Color { 240, 64, 64, 255 };
                DrawEllipseLines( cx, cy + r - 2, (float) ( r + 3 ), (float) ( ( r + 3 ) * 0.6f ), selCol );
            } else if ( hovered ) {
                DrawEllipseLines( cx, cy + r - 2, (float) ( r + 2 ), (float) ( ( r + 2 ) * 0.6f ), { 230, 230, 230, 160 } );
            }

            int tw = tex.width;
            int th = tex.height;
            DrawTexture( tex, cx - tw / 2, cy - th / 2, WHITE );

            // Directional turret cannon for Tank
            if ( e.kind == Entity_Tank ) {
                float fdx = FACING8_DX[e.facing & 7u];
                float fdy = FACING8_DY[e.facing & 7u];
                DrawLineEx( { (float) cx, (float) cy }, { (float) cx + fdx * 13.0f, (float) cy + fdy * 13.0f }, 3.0f, { 46, 52, 60, 255 } );
                DrawLineEx( { (float) cx, (float) cy }, { (float) cx + fdx * 12.0f, (float) cy + fdy * 12.0f }, 1.5f, { 188, 198, 210, 255 } );
            }

            // Worker carrying mineral/gas crystal
            if ( e.kind == Entity_Worker && e.cargoAmount > 0 ) {
                Color cargoCol = ( e.cargoKind == 1 ) ? Color { 96, 224, 255, 255 } : Color { 96, 248, 118, 255 };
                DrawRectangle( cx - 2, cy - 10, 4, 4, cargoCol );
                DrawRectangleLines( cx - 2, cy - 10, 4, 4, { 24, 34, 40, 255 } );
            }

            // Muzzle flash
            if ( e.muzzleFlashTicks > 0 ) {
                float fdx = FACING8_DX[e.facing & 7u];
                float fdy = FACING8_DY[e.facing & 7u];
                float dist = ( e.kind == Entity_Tank ) ? 14.0f : 8.0f;
                DrawCircle( (int) ( cx + fdx * dist ), (int) ( cy + fdy * dist ), ( e.kind == Entity_Tank ) ? 4.0f : 2.5f, { 255, 238, 120, 240 } );
            }

            if ( selected || hovered || e.hp < def.maxHp ) {
                draw_health_bar( cx, cy - th / 2 - 5, r * 2 + 4, e.hp, def.maxHp );
            }
        }
    }

    // 6. Projectiles
    for ( int32_t i = 0; i < MAX_PROJECTILES; ++i ) {
        const Projectile & pr = sim.projectiles[i];
        if ( !pr.active ) {
            continue;
        }
        float px = fx_to_float( pr.prevPos.x ) + ( fx_to_float( pr.pos.x ) - fx_to_float( pr.prevPos.x ) ) * interpAlpha - cam.x;
        float py = fx_to_float( pr.prevPos.y ) + ( fx_to_float( pr.pos.y ) - fx_to_float( pr.prevPos.y ) ) * interpAlpha - cam.y;
        float prevX = fx_to_float( pr.prevPos.x ) - cam.x;
        float prevY = fx_to_float( pr.prevPos.y ) - cam.y;

        if ( pr.sourceKind == Entity_Tank ) {
            DrawLine( (int) prevX, (int) prevY, (int) px, (int) py, { 255, 168, 64, 220 } );
            DrawCircle( (int) px, (int) py, 2.5f, { 255, 238, 148, 255 } );
        } else {
            DrawLine( (int) prevX, (int) prevY, (int) px, (int) py, { 255, 244, 140, 240 } );
            DrawPixel( (int) px, (int) py, WHITE );
        }
    }

    // 7. VFX Particles
    for ( int i = 0; i < MAX_VFX_PARTICLES; ++i ) {
        const VfxParticle & p = rc.particles[i];
        if ( !p.active ) {
            continue;
        }
        float alpha = p.life / p.maxLife;
        Color c = p.color;
        c.a = (unsigned char) ( alpha * 255.0f );
        int sz = p.isExplosion ? ( alpha > 0.5f ? 3 : 2 ) : 2;
        DrawRectangle( (int) ( p.x - cam.x ), (int) ( p.y - cam.y ), sz, sz, c );
    }

    // 8. Building placement footprint preview
    if ( input.mode == InputMode_BuildPlace && mouseVirtual.y < (float) VIEWPORT_H ) {
        const EntityDef & bDef = entity_def( input.placingKind );
        float worldX = mouseVirtual.x + cam.x;
        float worldY = mouseVirtual.y + cam.y;
        int32_t bx = (int32_t) floorf( worldX / (float) BUILD_TILE_PX ) - (int32_t) bDef.tileW / 2;
        int32_t by = (int32_t) floorf( worldY / (float) BUILD_TILE_PX ) - (int32_t) bDef.tileH / 2;

        uint16_t gIdx = RESOURCE_IDX_INVALID;
        bool valid = sim_can_place_building( sim, input.activePlayer, input.placingKind, bx, by, &gIdx );
        if ( valid && bDef.requiresGeyser && gIdx != RESOURCE_IDX_INVALID ) {
            bx = sim.resources[gIdx].buildX;
            by = sim.resources[gIdx].buildY;
        }

        int x0 = (int) floorf( (float) ( bx * BUILD_TILE_PX ) - cam.x );
        int y0 = (int) floorf( (float) ( by * BUILD_TILE_PX ) - cam.y );
        int w = (int) bDef.tileW * BUILD_TILE_PX;
        int h = (int) bDef.tileH * BUILD_TILE_PX;

        const Texture2D & ghostTex = rc.sprites.entitySprites[input.activePlayer % MAX_PLAYERS][input.placingKind];
        Color tint = valid ? Color { 140, 255, 160, 150 } : Color { 255, 96, 96, 150 };
        DrawTexture( ghostTex, x0, y0, tint );

        for ( int ty = 0; ty < (int) bDef.tileH; ++ty ) {
            for ( int tx = 0; tx < (int) bDef.tileW; ++tx ) {
                bool tileOk = valid || ( !bDef.requiresGeyser && map_can_place_building( sim.map, bx + tx, by + ty, 1, 1 ) );
                Color tcol = tileOk ? Color { 64, 240, 96, 110 } : Color { 240, 56, 56, 140 };
                DrawRectangle( x0 + tx * BUILD_TILE_PX, y0 + ty * BUILD_TILE_PX, BUILD_TILE_PX, BUILD_TILE_PX, tcol );
                DrawRectangleLines( x0 + tx * BUILD_TILE_PX, y0 + ty * BUILD_TILE_PX, BUILD_TILE_PX, BUILD_TILE_PX, tileOk ? Color { 96, 255, 128, 220 } : Color { 255, 96, 96, 220 } );
            }
        }
        (void) w;
        (void) h;
    }

    // 9. Selection Drag Box
    if ( input.draggingBox ) {
        float x0 = fminf( input.dragStartVirtual.x, input.dragCurVirtual.x );
        float y0 = fminf( input.dragStartVirtual.y, input.dragCurVirtual.y );
        float w = fabsf( input.dragCurVirtual.x - input.dragStartVirtual.x );
        float h = fabsf( input.dragCurVirtual.y - input.dragStartVirtual.y );
        DrawRectangle( (int) x0, (int) y0, (int) w, (int) h, { 64, 240, 96, 36 } );
        DrawRectangleLines( (int) x0, (int) y0, (int) w, (int) h, { 72, 248, 104, 230 } );
    }

    // 10. Targeting cursor indicator for Attack-Move / Patrol
    if ( ( input.mode == InputMode_AttackMove || input.mode == InputMode_Patrol ) && mouseVirtual.y < (float) VIEWPORT_H ) {
        Color c = ( input.mode == InputMode_AttackMove ) ? Color { 255, 64, 64, 240 } : Color { 96, 212, 255, 240 };
        int mx = (int) mouseVirtual.x;
        int my = (int) mouseVirtual.y;
        DrawCircleLines( mx, my, 6.0f, c );
        DrawLine( mx - 9, my, mx + 9, my, c );
        DrawLine( mx, my - 9, mx, my + 9, c );
    }

    EndScissorMode();
}

/*
==========================
Present 640x360 crisp pixel canvas to the window
==========================
*/
void render_present( const RenderContext & rc ) {
    ClearBackground( BLACK );
    Rectangle src = { 0.0f, 0.0f, (float) VIRTUAL_W, -(float) VIRTUAL_H }; // flip Y for OpenGL FBO
    Rectangle dst = render_get_present_rect();
    DrawTexturePro( rc.canvas.texture, src, dst, { 0.0f, 0.0f }, 0.0f, WHITE );
}
