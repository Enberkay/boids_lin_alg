use macroquad::prelude::*;
use nalgebra as na;
use ::rand::Rng;

type V2 = na::Vector2<f32>;
type M2 = na::Matrix2<f32>;

const N_BOIDS: usize = 200;
const MAX_SPEED: f32 = 120.0;
const MAX_FORCE: f32 = 80.0;
const PERCEPTION: f32 = 60.0;
const SEP_DIST: f32 = 24.0;

const W_SEP: f32 = 1.6;
const W_ALIGN: f32 = 1.0;
const W_COH: f32 = 0.8;

struct Boid {
    pos: V2,
    vel: V2,
}

fn limit(vec: V2, max_mag: f32) -> V2 {
    let m = vec.norm();
    if m > max_mag { vec * (max_mag / m) } else { vec }
}

fn to_vec2(v: V2) -> Vec2 { Vec2::new(v.x, v.y) }

fn wrap(mut p: V2, w: f32, h: f32) -> V2 {
    if p.x < 0.0 { p.x += w; }
    if p.x > w   { p.x -= w; }
    if p.y < 0.0 { p.y += h; }
    if p.y > h   { p.y -= h; }
    p
}

fn draw_boid(b: &Boid) {
    // Rotate the triangle to match the velocity direction using rotation matrix R(θ)
    let theta = b.vel.y.atan2(b.vel.x);
    let (c, s) = (theta.cos(), theta.sin());
    let r: M2 = M2::new(c, -s, s, c);

    let size = 8.0;
    let p_head = V2::new(size, 0.0);
    let p_l = V2::new(-size * 0.6,  size * 0.35);
    let p_r = V2::new(-size * 0.6, -size * 0.35);

    let w1 = r * p_head + b.pos;
    let w2 = r * p_l    + b.pos;
    let w3 = r * p_r    + b.pos;

    draw_triangle(to_vec2(w1), to_vec2(w2), to_vec2(w3), WHITE);
}

#[macroquad::main("Boids + Linear Algebra (Rust)")]
async fn main() {
    let (w, h) = (screen_width(), screen_height());

    // rand 0.9: use rng() instead of thread_rng()
    let mut rng = ::rand::rng();

    let mut boids: Vec<Boid> = (0..N_BOIDS).map(|_| {
        let pos = V2::new(
            rng.random_range(0.0..w),        // Previously gen_range -> now random_range
            rng.random_range(0.0..h),
        );
        let mut vel = V2::new(
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
        );
        if vel == V2::new(0.0, 0.0) { vel = V2::new(1.0, 0.0); }
        vel = vel.normalize() * rng.random_range(20.0..MAX_SPEED);
        Boid { pos, vel }
    }).collect();

    loop {
        let dt = get_frame_time();
        let (w, h) = (screen_width(), screen_height());

        let mut accels: Vec<V2> = vec![V2::new(0.0, 0.0); boids.len()];

        for i in 0..boids.len() {
            let (pos_i, vel_i) = (boids[i].pos, boids[i].vel);

            let mut sum_sep = V2::zeros();
            let mut sum_align = V2::zeros();
            let mut sum_coh = V2::zeros();
            let mut count = 0;
            let mut count_sep = 0;

            for (j, b) in boids.iter().enumerate() {
                if i == j { continue; }

                // Use shortest toroidal distance
                let mut diff = b.pos - pos_i;
                let dx = if diff.x.abs() > w * 0.5 { diff.x - w * diff.x.signum() } else { diff.x };
                let dy = if diff.y.abs() > h * 0.5 { diff.y - h * diff.y.signum() } else { diff.y };
                diff = V2::new(dx, dy);

                let d2 = diff.norm_squared();
                if d2 < PERCEPTION * PERCEPTION {
                    count += 1;
                    sum_align += b.vel;
                    sum_coh += b.pos;

                    if d2 < SEP_DIST * SEP_DIST {
                        let d = d2.sqrt().max(1e-3);
                        sum_sep -= diff / (d * d);
                        count_sep += 1;
                    }
                }
            }

            let mut steer = V2::zeros();

            if count > 0 {
                let desired = (sum_align / (count as f32)).normalize() * MAX_SPEED;
                let mut s = desired - vel_i;
                s = limit(s, MAX_FORCE);
                steer += W_ALIGN * s;
            }

            if count > 0 {
                let center = sum_coh / (count as f32);
                let desired = (center - pos_i).normalize() * MAX_SPEED;
                let mut s = desired - vel_i;
                s = limit(s, MAX_FORCE);
                steer += W_COH * s;
            }

            if count_sep > 0 {
                let desired = (sum_sep / (count_sep as f32)).normalize() * MAX_SPEED;
                let mut s = desired - vel_i;
                s = limit(s, MAX_FORCE);
                steer += W_SEP * s;
            }

            accels[i] = steer;
        }

        for (i, b) in boids.iter_mut().enumerate() {
            b.vel += accels[i] * dt;
            b.vel = limit(b.vel, MAX_SPEED);
            b.pos += b.vel * dt;
            b.pos = wrap(b.pos, w, h);
        }

        clear_background(BLACK);
        for b in &boids { draw_boid(b); }

        draw_text(
            &format!("N={}, perception={}, sep={}, max_speed={}, max_force={}",
                     boids.len(), PERCEPTION as i32, SEP_DIST as i32, MAX_SPEED as i32, MAX_FORCE as i32),
            20.0, 30.0, 24.0, GRAY);

        next_frame().await
    }
}
