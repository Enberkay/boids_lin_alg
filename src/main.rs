use macroquad::prelude::*;
use nalgebra as na;
use ::rand::Rng;

type V2 = na::Vector2<f32>;
type M2 = na::Matrix2<f32>;

const N_BOIDS: usize = 600;
const MAX_SPEED: f32 = 120.0;
const MAX_FORCE: f32 = 80.0;
const PERCEPTION: f32 = 60.0;
const SEP_DIST: f32 = 24.0;

const W_SEP: f32 = 1.6;
const W_ALIGN: f32 = 1.0;
const W_COH: f32 = 0.8;

// ─────────────────────────────────────────────
// Spatial Hash Grid
// - cell_size ≈ PERCEPTION
// - Toroidal world: index cells with rem_euclid
struct Grid {
    cell: f32,
    cols: i32,
    rows: i32,
    buckets: Vec<Vec<usize>>, // per-cell list of boid indices
    w: f32,
    h: f32,
}

impl Grid {
    fn new(w: f32, h: f32, cell: f32) -> Self {
        let cols = (w / cell).ceil().max(1.0) as i32;
        let rows = (h / cell).ceil().max(1.0) as i32;
        let buckets = vec![Vec::with_capacity(16); (cols * rows) as usize];
        Grid {
            cell,
            cols,
            rows,
            buckets,
            w,
            h,
        }
    }

    fn clear_and_resize(&mut self, w: f32, h: f32) {
        // Recompute grid if window size changed; else just clear buckets
        let cols = (w / self.cell).ceil().max(1.0) as i32;
        let rows = (h / self.cell).ceil().max(1.0) as i32;
        if cols != self.cols || rows != self.rows {
            self.cols = cols;
            self.rows = rows;
            self.buckets = vec![Vec::with_capacity(16); (cols * rows) as usize];
        } else {
            for b in &mut self.buckets {
                b.clear();
            }
        }
        self.w = w;
        self.h = h;
    }

    #[inline]
    fn cell_of(&self, p: V2) -> (i32, i32) {
        let cx = (p.x / self.cell).floor() as i32;
        let cy = (p.y / self.cell).floor() as i32;
        (cx.rem_euclid(self.cols), cy.rem_euclid(self.rows))
    }

    #[inline]
    fn idx(&self, cx: i32, cy: i32) -> usize {
        (cy.rem_euclid(self.rows) * self.cols + cx.rem_euclid(self.cols)) as usize
    }

    #[inline]
    fn insert(&mut self, id: usize, p: V2) {
        let (cx, cy) = self.cell_of(p);
        let i = self.idx(cx, cy);
        self.buckets[i].push(id);
    }

    // Collect neighbors from the 3x3 neighborhood (toroidal via rem_euclid)
    fn collect_neighbors(&self, p: V2, out: &mut Vec<usize>) {
        let (cx, cy) = self.cell_of(p);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let nx = cx + dx;
                let ny = cy + dy;
                let i = self.idx(nx, ny);
                out.extend(self.buckets[i].iter().copied());
            }
        }
    }
}

// ─────────────────────────────────────────────
// Boids
struct Boid {
    pos: V2,
    vel: V2,
}

fn limit(vec: V2, max_mag: f32) -> V2 {
    let m = vec.norm();
    if m > max_mag {
        vec * (max_mag / m)
    } else {
        vec
    }
}
fn to_vec2(v: V2) -> Vec2 {
    Vec2::new(v.x, v.y)
}

fn wrap(mut p: V2, w: f32, h: f32) -> V2 {
    if p.x < 0.0 {
        p.x += w;
    }
    if p.x >= w {
        p.x -= w;
    }
    if p.y < 0.0 {
        p.y += h;
    }
    if p.y >= h {
        p.y -= h;
    }
    p
}

#[inline]
fn minimal_toroidal_delta(diff: V2, w: f32, h: f32) -> V2 {
    let dx = if diff.x.abs() > w * 0.5 {
        diff.x - w * diff.x.signum()
    } else {
        diff.x
    };
    let dy = if diff.y.abs() > h * 0.5 {
        diff.y - h * diff.y.signum()
    } else {
        diff.y
    };
    V2::new(dx, dy)
}

fn draw_boid(b: &Boid) {
    // Rotate triangle to face the velocity direction using R(θ)
    let theta = b.vel.y.atan2(b.vel.x);
    let (c, s) = (theta.cos(), theta.sin());
    let r: M2 = M2::new(c, -s, s, c);

    let size = 8.0;
    let p_head = V2::new(size, 0.0);
    let p_l = V2::new(-size * 0.6, size * 0.35);
    let p_r = V2::new(-size * 0.6, -size * 0.35);

    let w1 = r * p_head + b.pos;
    let w2 = r * p_l + b.pos;
    let w3 = r * p_r + b.pos;

    draw_triangle(to_vec2(w1), to_vec2(w2), to_vec2(w3), WHITE);
}

#[macroquad::main("Boids + Spatial Hash Grid (Rust)")]
async fn main() {
    let (mut w, mut h) = (screen_width(), screen_height());
    let mut rng = ::rand::rng();

    let mut boids: Vec<Boid> = (0..N_BOIDS)
        .map(|_| {
            let pos = V2::new(rng.random_range(0.0..w), rng.random_range(0.0..h));
            let mut vel = V2::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0));
            if vel == V2::new(0.0, 0.0) {
                vel = V2::new(1.0, 0.0);
            }
            vel = vel.normalize() * rng.random_range(20.0..MAX_SPEED);
            Boid { pos, vel }
        })
        .collect();

    let mut grid = Grid::new(w, h, PERCEPTION.max(1.0));

    // Scratch buffer to reduce per-frame allocations
    let mut neighbor_buf: Vec<usize> = Vec::with_capacity(128);

    loop {
        let dt = get_frame_time();
    // Window size may change (fullscreen/resize)
        w = screen_width();
        h = screen_height();

    // ── Build grid (O(N))
        grid.clear_and_resize(w, h);
        for (i, b) in boids.iter().enumerate() {
            grid.insert(i, b.pos);
        }

        let r2_perc = PERCEPTION * PERCEPTION;
        let r2_sep = SEP_DIST * SEP_DIST;

    // ── For each boid: query neighbors from the 3x3 cells (≈ O(k))
        let mut accels: Vec<V2> = vec![V2::zeros(); boids.len()];

        for i in 0..boids.len() {
            let (pos_i, vel_i) = (boids[i].pos, boids[i].vel);

            neighbor_buf.clear();
            grid.collect_neighbors(pos_i, &mut neighbor_buf);

            let mut sum_sep = V2::zeros();
            let mut sum_align = V2::zeros();
            let mut sum_coh = V2::zeros();
            let mut count = 0;
            let mut count_sep = 0;

            for &j in &neighbor_buf {
                if j == i {
                    continue;
                }
                let bj = &boids[j];

                // Shortest toroidal offset
                let diff = minimal_toroidal_delta(bj.pos - pos_i, w, h);
                let d2 = diff.norm_squared();

                if d2 < r2_perc {
                    count += 1;
                    sum_align += bj.vel;
                    sum_coh += bj.pos;

                    if d2 < r2_sep {
                        let d = d2.sqrt().max(1e-3);
                        sum_sep -= diff / (d * d); // repulsion ~ 1/d^2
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

    // ── Update state
        for (i, b) in boids.iter_mut().enumerate() {
            b.vel += accels[i] * dt;
            b.vel = limit(b.vel, MAX_SPEED);
            b.pos += b.vel * dt;
            b.pos = wrap(b.pos, w, h);
        }

    // ── Render
        clear_background(BLACK);
        for b in &boids {
            draw_boid(b);
        }

        draw_text(
            &format!(
                "N={}  cell={}  grid={}x{}  perception={}  (Spatial Hash)",
                boids.len(),
                PERCEPTION as i32,
                grid.cols,
                grid.rows,
                PERCEPTION as i32
            ),
            20.0,
            30.0,
            24.0,
            GRAY,
        );

        next_frame().await
    }
}
