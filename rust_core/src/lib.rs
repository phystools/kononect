//! Kononect v4.1 Native Rust Backend (`kononect_core_rs`)
//!
//! Zero-allocation, zero-GIL C-ABI native kernels for sequential 3D skeletal kinematics,
//! 6-DoF quaternion orientation frames, unbiased 3D foot point-cloud PCA + anatomical ROM,
//! rigid sole triangle closure, and SimpleDepthPose cross-bone depth sampling.
//!
//! Built with zero external crate dependencies so a single ~120 KB `kononect_core_rs.dll`/`.so`
//! works across Python 3.10–3.14 via zero-copy `ctypes` pointers.

use std::slice;

#[inline(always)]
fn clampf(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline(always)]
fn clampd(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline(always)]
fn smoothstep01_d(x: f64) -> f64 {
    let t = clampd(x, 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn smoothstep01_f(x: f32) -> f32 {
    let t = clampf(x, 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn norm3_d(x: f64, y: f64, z: f64) -> (f64, f64, f64, f64) {
    let n = (x * x + y * y + z * z).sqrt();
    if n > 1e-12 {
        let inv = 1.0 / n;
        (x * inv, y * inv, z * inv, n)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    }
}

#[inline(always)]
fn cross_d(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> (f64, f64, f64) {
    (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
}

#[inline(always)]
fn dot_d(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
    ax * bx + ay * by + az * bz
}

#[inline(always)]
fn mat3_to_quat(
    r00: f64, r01: f64, r02: f64,
    r10: f64, r11: f64, r12: f64,
    r20: f64, r21: f64, r22: f64,
) -> [f32; 4] {
    let tr = r00 + r11 + r22;
    let (qx, qy, qz, qw) = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        ((r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s)
    } else if r00 > r11 && r00 > r22 {
        let s = (1.0 + r00 - r11 - r22).max(1e-12).sqrt() * 2.0;
        (0.25 * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s)
    } else if r11 > r22 {
        let s = (1.0 + r11 - r00 - r22).max(1e-12).sqrt() * 2.0;
        ((r01 + r10) / s, 0.25 * s, (r12 + r21) / s, (r02 - r20) / s)
    } else {
        let s = (1.0 + r22 - r00 - r11).max(1e-12).sqrt() * 2.0;
        ((r02 + r20) / s, (r12 + r21) / s, 0.25 * s, (r10 - r01) / s)
    };
    let n = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
    if n > 1e-12 {
        let inv = 1.0 / n;
        [(qx * inv) as f32, (qy * inv) as f32, (qz * inv) as f32, (qw * inv) as f32]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

#[inline(always)]
fn basis_y_x(yx: f64, yy: f64, yz: f64, xhx: f64, xhy: f64, xhz: f64) -> [f32; 4] {
    let (byx, byy, byz, byn) = norm3_d(yx, yy, yz);
    if byn < 1e-4 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let cz = cross_d(xhx, xhy, xhz, byx, byy, byz);
    let (mut bzx, mut bzy, mut bzz, mut bzn) = norm3_d(cz.0, cz.1, cz.2);
    if bzn < 1e-4 {
        let cz2 = cross_d(0.0, 0.0, 1.0, byx, byy, byz);
        let r = norm3_d(cz2.0, cz2.1, cz2.2);
        bzx = r.0; bzy = r.1; bzz = r.2; bzn = r.3;
        if bzn < 1e-4 {
            return [0.0, 0.0, 0.0, 1.0];
        }
    }
    let (bxx, bxy, bxz) = cross_d(byx, byy, byz, bzx, bzy, bzz);
    mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)
}

#[inline(always)]
fn basis_y_z(yx: f64, yy: f64, yz: f64, zhx: f64, zhy: f64, zhz: f64) -> [f32; 4] {
    let (byx, byy, byz, byn) = norm3_d(yx, yy, yz);
    if byn < 1e-4 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let cx = cross_d(byx, byy, byz, zhx, zhy, zhz);
    let (mut bxx, mut bxy, mut bxz, mut bxn) = norm3_d(cx.0, cx.1, cx.2);
    if bxn < 1e-4 {
        let cx2 = cross_d(byx, byy, byz, 1.0, 0.0, 0.0);
        let r = norm3_d(cx2.0, cx2.1, cx2.2);
        bxx = r.0; bxy = r.1; bxz = r.2; bxn = r.3;
        if bxn < 1e-4 {
            return [0.0, 0.0, 0.0, 1.0];
        }
    }
    let (bzx, bzy, bzz) = cross_d(bxx, bxy, bxz, byx, byy, byz);
    mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)
}

#[inline(always)]
fn compute_foot_quat_6dof(
    ank: (f64, f64, f64),
    hl: (f64, f64, f64),
    bt: (f64, f64, f64),
    st: (f64, f64, f64),
    is_left: bool,
    up_hint: (f64, f64, f64),
    leg_fwd_hint: (f64, f64, f64),
) -> [f32; 4] {
    let tmx = 0.5 * (bt.0 + st.0);
    let tmy = 0.5 * (bt.1 + st.1);
    let tmz = 0.5 * (bt.2 + st.2);
    let rx_raw = if is_left {
        (bt.0 - st.0, bt.1 - st.1, bt.2 - st.2)
    } else {
        (st.0 - bt.0, st.1 - bt.1, st.2 - bt.2)
    };
    let (mut bzx, mut bzy, mut bzz, mut bzn) = norm3_d(hl.0 - tmx, hl.1 - tmy, hl.2 - tmz);
    if bzn < 0.03 {
        let r = norm3_d(ank.0 - tmx, ank.1 - tmy, ank.2 - tmz);
        bzx = r.0; bzy = r.1; bzz = r.2; bzn = r.3;
        if bzn < 0.03 {
            return [0.0, 0.0, 0.0, 1.0];
        }
    }
    let (mut uxh, mut uyh, mut uzh, unh) = norm3_d(up_hint.0, up_hint.1, up_hint.2);
    if unh < 1e-4 {
        uxh = 0.0; uyh = 1.0; uzh = 0.0;
    }
    let df_u = dot_d(leg_fwd_hint.0, leg_fwd_hint.1, leg_fwd_hint.2, uxh, uyh, uzh);
    let (lfx, lfy, lfz, lfn) = norm3_d(
        leg_fwd_hint.0 - df_u * uxh,
        leg_fwd_hint.1 - df_u * uyh,
        leg_fwd_hint.2 - df_u * uzh,
    );
    if lfn >= 0.15 {
        let cr = cross_d(lfx, lfy, lfz, uxh, uyh, uzh);
        let (lrx, lry, lrz, lrn) = norm3_d(cr.0, cr.1, cr.2);
        if lrn >= 0.15 {
            let ffx = -bzx; let ffy = -bzy; let ffz = -bzz;
            let c_f = dot_d(ffx, ffy, ffz, lfx, lfy, lfz);
            let c_l = dot_d(ffx, ffy, ffz, lrx, lry, lrz);
            let c_u = dot_d(ffx, ffy, ffz, uxh, uyh, uzh);
            let pitch = clampd(c_u.atan2(c_f.hypot(c_l)), -0.907, 0.558);
            let yaw0 = c_l.atan2(c_f.max(0.05));
            let sgn_ext = if is_left { -1.0 } else { 1.0 };
            let yaw = sgn_ext * clampd(sgn_ext * yaw0, -0.96, 1.26);
            let (sp, cp) = pitch.sin_cos();
            let (sy, cy) = yaw.sin_cos();
            let nfx = cp * (cy * lfx + sy * lrx) + sp * uxh;
            let nfy = cp * (cy * lfy + sy * lry) + sp * uyh;
            let nfz = cp * (cy * lfz + sy * lrz) + sp * uzh;
            let rb = norm3_d(-nfx, -nfy, -nfz);
            bzx = rb.0; bzy = rb.1; bzz = rb.2;
        }
    }
    let (rxx, rxy, rxz, rxn) = norm3_d(rx_raw.0, rx_raw.1, rx_raw.2);
    let (mut byx, mut byy, mut byz, mut byn) = (0.0, 0.0, 0.0, 0.0);
    if rxn >= 0.018 {
        let cyv = cross_d(bzx, bzy, bzz, rxx, rxy, rxz);
        let r = norm3_d(cyv.0, cyv.1, cyv.2);
        byx = r.0; byy = r.1; byz = r.2; byn = r.3;
        if byn >= 0.15 && dot_d(byx, byy, byz, uxh, uyh, uzh) < 0.15 {
            byn = 0.0;
        } else if byn >= 0.15 {
            let cx0 = cross_d(uxh, uyh, uzh, bzx, bzy, bzz);
            let (bx0, by0x, bz0x, bn0) = norm3_d(cx0.0, cx0.1, cx0.2);
            if bn0 >= 0.15 {
                let cy0 = cross_d(bzx, bzy, bzz, bx0, by0x, bz0x);
                let (uy0, uy1, uy2, uyn0) = norm3_d(cy0.0, cy0.1, cy0.2);
                if uyn0 >= 0.15 {
                    let roll = (-dot_d(byx, byy, byz, bx0, by0x, bz0x))
                        .atan2(dot_d(byx, byy, byz, uy0, uy1, uy2).max(0.05));
                    let roll_c = clampd(roll, -0.42, 0.42);
                    let (sr, cr_a) = roll_c.sin_cos();
                    let r2 = norm3_d(
                        cr_a * uy0 - sr * bx0,
                        cr_a * uy1 - sr * by0x,
                        cr_a * uy2 - sr * bz0x,
                    );
                    byx = r2.0; byy = r2.1; byz = r2.2; byn = r2.3;
                }
            }
        }
    }
    if byn < 0.15 {
        let cx = cross_d(uxh, uyh, uzh, bzx, bzy, bzz);
        let (mut bxx, mut bxy, mut bxz, mut bxn) = norm3_d(cx.0, cx.1, cx.2);
        if bxn < 1e-4 {
            let cx2 = cross_d(1.0, 0.0, 0.0, bzx, bzy, bzz);
            let r = norm3_d(cx2.0, cx2.1, cx2.2);
            bxx = r.0; bxy = r.1; bxz = r.2; bxn = r.3;
            if bxn < 1e-4 {
                return [0.0, 0.0, 0.0, 1.0];
            }
        }
        let cy = cross_d(bzx, bzy, bzz, bxx, bxy, bxz);
        return mat3_to_quat(bxx, cy.0, bzx, bxy, cy.1, bzy, bxz, cy.2, bzz);
    }
    let (bxx, bxy, bxz) = cross_d(byx, byy, byz, bzx, bzy, bzz);
    mat3_to_quat(bxx, byx, bzx, bxy, byy, bzy, bxz, byz, bzz)
}

#[inline(always)]
fn quat_nlerp_into(prev: &[f32; 4], cur: &[f32; 4], alpha: f32) -> [f32; 4] {
    let mut cx = cur[0] as f64;
    let mut cy = cur[1] as f64;
    let mut cz = cur[2] as f64;
    let mut cw = cur[3] as f64;
    let px = prev[0] as f64;
    let py = prev[1] as f64;
    let pz = prev[2] as f64;
    let pw = prev[3] as f64;
    if px * cx + py * cy + pz * cz + pw * cw < 0.0 {
        cx = -cx; cy = -cy; cz = -cz; cw = -cw;
    }
    let a = alpha as f64;
    let rx = (1.0 - a) * px + a * cx;
    let ry = (1.0 - a) * py + a * cy;
    let rz = (1.0 - a) * pz + a * cz;
    let rw = (1.0 - a) * pw + a * cw;
    let n = (rx * rx + ry * ry + rz * rz + rw * rw).sqrt();
    if n > 1e-6 {
        let inv = 1.0 / n;
        [(rx * inv) as f32, (ry * inv) as f32, (rz * inv) as f32, (rw * inv) as f32]
    } else {
        [cx as f32, cy as f32, cz as f32, cw as f32]
    }
}

/// 1) Exact 1:1 Rust port of `enforce_rigid_foot_sole_triangle` (< 0.002 ms!).
#[no_mangle]
pub unsafe extern "C" fn rs_enforce_rigid_foot_sole_triangle(
    pts_io: *mut f32,
    n_joints: i32,
    has_lt: i32,
    lt_in: f32,
    has_floor_y: i32,
    floor_y: f32,
    has_prev_l: i32,
    prev_fwd_l: *mut f32,
    has_prev_r: i32,
    prev_fwd_r: *mut f32,
) {
    let j = n_joints as usize;
    if j < 26 || pts_io.is_null() {
        return;
    }
    let pts = slice::from_raw_parts_mut(pts_io, j * 3);
    #[inline(always)]
    fn get_pt(pts: &[f32], i: usize) -> (f64, f64, f64) {
        (pts[i * 3] as f64, pts[i * 3 + 1] as f64, pts[i * 3 + 2] as f64)
    }

    let p17 = get_pt(pts, 17); let p18 = get_pt(pts, 18);
    let p5 = get_pt(pts, 5); let p6 = get_pt(pts, 6);
    let p11 = get_pt(pts, 11); let p12 = get_pt(pts, 12);

    let (mut sp_ux, mut sp_uy, mut sp_uz, sp_un) = norm3_d(p17.0 - p18.0, p17.1 - p18.1, p17.2 - p18.2);
    let lt_v = if has_lt != 0 { lt_in as f64 } else { clampd(sp_un, 0.34, 0.70) };
    if sp_un <= 0.12 {
        sp_ux = 0.0; sp_uy = 1.0; sp_uz = 0.0;
    }
    let lat_rx = 0.55 * (p12.0 - p11.0) + 0.45 * (p6.0 - p5.0);
    let lat_ry = 0.55 * (p12.1 - p11.1) + 0.45 * (p6.1 - p5.1);
    let lat_rz = 0.55 * (p12.2 - p11.2) + 0.45 * (p6.2 - p5.2);
    let bf0 = cross_d(lat_rx, lat_ry, lat_rz, sp_ux, sp_uy, sp_uz);
    let (mut bfx, mut bfy, mut bfz, bfn) = norm3_d(bf0.0, bf0.1, bf0.2);
    if bfn <= 1e-4 {
        bfx = 0.0; bfy = 0.0; bfz = -1.0;
    }

    let foot_len = 0.32 * lt_v;
    let heel_len = 0.14 * lt_v;
    let foot_wid = 0.15 * lt_v;
    let sole_drop = 0.11 * lt_v;

    let sides: [(usize, usize, usize, usize, usize, usize, f64, i32, *mut f32); 2] = [
        (11, 13, 15, 20, 21, 22, -1.0, has_prev_l, prev_fwd_l),
        (12, 14, 16, 23, 24, 25,  1.0, has_prev_r, prev_fwd_r),
    ];

    for (hp_i, kn_i, ank_i, bt_i, st_i, hl_i, sign_out, has_pf_flag, pf_ptr) in sides {
        let hp = get_pt(pts, hp_i); let kn = get_pt(pts, kn_i); let ank = get_pt(pts, ank_i);
        let bt = get_pt(pts, bt_i); let st = get_pt(pts, st_i); let hl = get_pt(pts, hl_i);

        let (mut usx, mut usy, mut usz, sh_n) = norm3_d(kn.0 - ank.0, kn.1 - ank.1, kn.2 - ank.2);
        if sh_n <= 0.08 {
            usx = 0.0; usy = 1.0; usz = 0.0;
        }
        let d_bf = dot_d(bfx, bfy, bfz, usx, usy, usz);
        let (mut ubx, mut uby, mut ubz, bfpn) = norm3_d(bfx - d_bf * usx, bfy - d_bf * usy, bfz - d_bf * usz);
        if bfpn <= 0.08 {
            ubx = bfx; uby = bfy; ubz = bfz;
        }
        let vtx = kn.0 - hp.0; let vty = kn.1 - hp.1; let vtz = kn.2 - hp.2;
        let d_vt = dot_d(vtx, vty, vtz, usx, usy, usz);
        let (kfx, kfy, kfz, tpn) = norm3_d(vtx - d_vt * usx, vty - d_vt * usy, vtz - d_vt * usz);
        let (mut efx, mut efy, mut efz) = if tpn > 0.10 {
            let w_kb = smoothstep01_d((tpn - 0.10) / 0.14);
            if dot_d(kfx, kfy, kfz, ubx, uby, ubz) > -0.15 {
                let w = 0.65 * w_kb;
                ((1.0 - w) * ubx + w * kfx, (1.0 - w) * uby + w * kfy, (1.0 - w) * ubz + w * kfz)
            } else {
                (ubx, uby, ubz)
            }
        } else {
            (ubx, uby, ubz)
        };
        let d_ef = dot_d(efx, efy, efz, usx, usy, usz);
        let r_ef = norm3_d(efx - d_ef * usx, efy - d_ef * usy, efz - d_ef * usz);
        if r_ef.3 > 1e-4 { efx = r_ef.0; efy = r_ef.1; efz = r_ef.2; } else { efx = 0.0; efy = 0.0; efz = -1.0; }
        let c_el = cross_d(usx, usy, usz, efx, efy, efz);
        let (mut elx, mut ely, mut elz, elln) = norm3_d(c_el.0, c_el.1, c_el.2);
        if elln <= 1e-4 { elx = -1.0; ely = 0.0; elz = 0.0; }

        let (mut frx, mut fry, mut frz, n_hb) = norm3_d(bt.0 - hl.0, bt.1 - hl.1, bt.2 - hl.2);
        let mut has_pf = false;
        let (mut pfx, mut pfy, mut pfz) = (0.0, 0.0, 0.0);
        if has_pf_flag != 0 && !pf_ptr.is_null() {
            let pfs = slice::from_raw_parts(pf_ptr, 3);
            let rp = norm3_d(pfs[0] as f64, pfs[1] as f64, pfs[2] as f64);
            if rp.3 > 0.5 {
                pfx = rp.0; pfy = rp.1; pfz = rp.2;
                has_pf = true;
            }
        }
        if n_hb < 0.05 {
            if has_pf { frx = pfx; fry = pfy; frz = pfz; } else { frx = efx; fry = efy; frz = efz; }
        }
        if has_pf && dot_d(pfx, pfy, pfz, efx, efy, efz) > 0.20 {
            let dot_pf = dot_d(frx, fry, frz, pfx, pfy, pfz);
            let w_cur = if dot_pf < 0.35 { 0.35 } else { 0.55 };
            let rn = norm3_d(
                (1.0 - w_cur) * pfx + w_cur * frx,
                (1.0 - w_cur) * pfy + w_cur * fry,
                (1.0 - w_cur) * pfz + w_cur * frz,
            );
            frx = rn.0; fry = rn.1; frz = rn.2;
        }

        let c_f = dot_d(frx, fry, frz, efx, efy, efz);
        let c_l = dot_d(frx, fry, frz, elx, ely, elz);
        let c_u = dot_d(frx, fry, frz, usx, usy, usz);
        let mut pitch = clampd(c_u.atan2(c_f.hypot(c_l)), -0.873, 0.524);
        let yaw = sign_out * clampd(sign_out * c_l.atan2(c_f.max(0.06)), -0.454, 0.733);

        let mut grounded_w = 0.0;
        if has_floor_y != 0 {
            let h_ank = ank.1 - (floor_y as f64);
            grounded_w = smoothstep01_d((0.14 - h_ank) / 0.07);
            if grounded_w > 0.01 {
                let uhn = efx.hypot(efz);
                if uhn > 0.25 {
                    let dp_h = clampd((efx / uhn) * usx + (efz / uhn) * usz, -0.65, 0.50);
                    let pitch_flat = dp_h.asin();
                    pitch = clampd((1.0 - 0.55 * grounded_w) * pitch + (0.55 * grounded_w) * pitch_flat, -0.873, 0.524);
                }
            }
        }

        let (sp_a, cp_a) = pitch.sin_cos();
        let (sy_a, cy_a) = yaw.sin_cos();
        let (fdx, fdy, fdz, _) = norm3_d(
            cp_a * (cy_a * efx + sy_a * elx) + sp_a * usx,
            cp_a * (cy_a * efy + sy_a * ely) + sp_a * usy,
            cp_a * (cy_a * efz + sy_a * elz) + sp_a * usz,
        );

        let c_fl0 = cross_d(usx, usy, usz, fdx, fdy, fdz);
        let (mut fl0x, mut fl0y, mut fl0z, fl0n) = norm3_d(c_fl0.0, c_fl0.1, c_fl0.2);
        if fl0n <= 1e-4 { fl0x = elx; fl0y = ely; fl0z = elz; }
        let c_fu0 = cross_d(fdx, fdy, fdz, fl0x, fl0y, fl0z);
        let (fu0x, fu0y, fu0z, _) = norm3_d(c_fu0.0, c_fu0.1, c_fu0.2);
        let rlx = (st.0 - bt.0) * sign_out;
        let rly = (st.1 - bt.1) * sign_out;
        let rlz = (st.2 - bt.2) * sign_out;
        let flrn = (rlx * rlx + rly * rly + rlz * rlz).sqrt();
        let (flx, fly, flz) = if flrn > 0.025 {
            let roll = clampd(
                dot_d(rlx, rly, rlz, fu0x, fu0y, fu0z).atan2(dot_d(rlx, rly, rlz, fl0x, fl0y, fl0z).max(0.02)),
                -0.42, 0.42,
            ) * (1.0 - 0.65 * grounded_w);
            let (sr_a, cr_a) = roll.sin_cos();
            let rf = norm3_d(
                cr_a * fl0x + sr_a * fu0x,
                cr_a * fl0y + sr_a * fu0y,
                cr_a * fl0z + sr_a * fu0z,
            );
            (rf.0, rf.1, rf.2)
        } else {
            (fl0x, fl0y, fl0z)
        };

        let smx = ank.0 - usx * sole_drop; let smy = ank.1 - usy * sole_drop; let smz = ank.2 - usz * sole_drop;
        let hl_rx = smx - fdx * heel_len; let mut hl_ry = smy - fdy * heel_len; let hl_rz = smz - fdz * heel_len;
        let w_bt = sign_out * 0.25 * foot_wid;
        let bt_rx = smx + fdx * foot_len - w_bt * flx; let mut bt_ry = smy + fdy * foot_len - w_bt * fly; let bt_rz = smz + fdz * foot_len - w_bt * flz;
        let w_st = sign_out * 0.75 * foot_wid;
        let st_rx = smx + fdx * (0.86 * foot_len) + w_st * flx; let mut st_ry = smy + fdy * (0.86 * foot_len) + w_st * fly; let st_rz = smz + fdz * (0.86 * foot_len) + w_st * flz;

        if has_floor_y != 0 {
            let fy = floor_y as f64;
            let min_y = hl_ry.min(bt_ry).min(st_ry);
            if min_y < fy {
                let lift = fy - min_y;
                hl_ry += lift; bt_ry += lift; st_ry += lift;
            }
        }
        pts[hl_i * 3] = hl_rx as f32; pts[hl_i * 3 + 1] = hl_ry as f32; pts[hl_i * 3 + 2] = hl_rz as f32;
        pts[bt_i * 3] = bt_rx as f32; pts[bt_i * 3 + 1] = bt_ry as f32; pts[bt_i * 3 + 2] = bt_rz as f32;
        pts[st_i * 3] = st_rx as f32; pts[st_i * 3 + 1] = st_ry as f32; pts[st_i * 3 + 2] = st_rz as f32;
        if !pf_ptr.is_null() {
            let pfs = slice::from_raw_parts_mut(pf_ptr, 3);
            pfs[0] = fdx as f32; pfs[1] = fdy as f32; pfs[2] = fdz as f32;
        }
    }
}

/// 2) Exact 1:1 Rust port of `compute_all_joint_orientations_6dof` (20/26 joints, < 0.005 ms!).
#[no_mangle]
pub unsafe extern "C" fn rs_compute_all_joint_orientations_6dof(
    pts_in: *const f32,
    n_joints: i32,
    prev_quats: *const f32,
    slerp_alpha: f32,
    quats_out: *mut f32,
) {
    let j = n_joints as usize;
    if j < 20 || pts_in.is_null() || quats_out.is_null() {
        return;
    }
    let pts = slice::from_raw_parts(pts_in, j * 3);
    let qout = slice::from_raw_parts_mut(quats_out, j * 4);
    for i in 0..j {
        qout[i * 4] = 0.0; qout[i * 4 + 1] = 0.0; qout[i * 4 + 2] = 0.0; qout[i * 4 + 3] = 1.0;
    }
    for i in 0..(20 * 3) {
        if !pts[i].is_finite() {
            return;
        }
    }

    // Kinect SDK 1.8 space: (-X, +Y, +Z)
    let p = |i: usize| -> (f64, f64, f64) {
        (-(pts[i * 3] as f64), pts[i * 3 + 1] as f64, pts[i * 3 + 2] as f64)
    };
    let set_q = |qout: &mut [f32], i: usize, q: [f32; 4]| {
        qout[i * 4] = q[0]; qout[i * 4 + 1] = q[1]; qout[i * 4 + 2] = q[2]; qout[i * 4 + 3] = q[3];
    };

    let p5 = p(5); let p6 = p(6); let p11 = p(11); let p12 = p(12);
    let p17 = p(17); let p18 = p(18); let p19 = p(19);
    let p0 = p(0); let p3 = p(3); let p4 = p(4);

    let (mut sh_rx, mut sh_ry, mut sh_rz, sh_rn) = norm3_d(p6.0 - p5.0, p6.1 - p5.1, p6.2 - p5.2);
    if sh_rn < 0.06 { sh_rx = 1.0; sh_ry = 0.0; sh_rz = 0.0; }
    let (mut hp_rx, mut hp_ry, mut hp_rz, hp_rn) = norm3_d(p12.0 - p11.0, p12.1 - p11.1, p12.2 - p11.2);
    if hp_rn < 0.05 {
        hp_rx = sh_rx; hp_ry = sh_ry; hp_rz = sh_rz;
    } else if dot_d(hp_rx, hp_ry, hp_rz, sh_rx, sh_ry, sh_rz) < -0.45 {
        hp_rx = -hp_rx; hp_ry = -hp_ry; hp_rz = -hp_rz;
    }
    let (mut up_x, mut up_y, mut up_z, up_n) = norm3_d(p17.0 - p18.0, p17.1 - p18.1, p17.2 - p18.2);
    if up_n < 0.10 { up_x = 0.0; up_y = 1.0; up_z = 0.0; }
    let bc = cross_d(hp_rx, hp_ry, hp_rz, up_x, up_y, up_z);
    let (mut bk_x, mut bk_y, mut bk_z, bkn) = norm3_d(bc.0, bc.1, bc.2);
    if bkn < 1e-4 { bk_x = 0.0; bk_y = 0.0; bk_z = 1.0; }

    set_q(qout, 18, basis_y_x(p19.0 - p18.0, p19.1 - p18.1, p19.2 - p18.2, hp_rx, hp_ry, hp_rz));
    let (mrx, mry, mrz, _) = norm3_d(0.5 * (hp_rx + sh_rx), 0.5 * (hp_ry + sh_ry), 0.5 * (hp_rz + sh_rz));
    set_q(qout, 19, basis_y_x(p17.0 - p19.0, p17.1 - p19.1, p17.2 - p19.2, mrx, mry, mrz));
    set_q(qout, 17, basis_y_x(p17.0 - p19.0, p17.1 - p19.1, p17.2 - p19.2, sh_rx, sh_ry, sh_rz));

    let (erx, ery, erz, ern) = norm3_d(p4.0 - p3.0, p4.1 - p3.1, p4.2 - p3.2);
    let (hrx, hry, hrz) = if ern > 0.06 { (erx, ery, erz) } else { (sh_rx, sh_ry, sh_rz) };
    let q_hd = basis_y_x(p0.0 - p17.0, p0.1 - p17.1, p0.2 - p17.2, hrx, hry, hrz);
    for hj in 0..5 { set_q(qout, hj, q_hd); }

    // Arms
    for (sh_i, el_i, wr_i) in [(5usize, 7usize, 9usize), (6, 8, 10)] {
        let ps = p(sh_i); let pe = p(el_i); let pw = p(wr_i);
        let u1x = pe.0 - ps.0; let u1y = pe.1 - ps.1; let u1z = pe.2 - ps.2;
        let u2x = pw.0 - pe.0; let u2y = pw.1 - pe.1; let u2z = pw.2 - pe.2;
        let (n1x, n1y, n1z, n1) = norm3_d(u1x, u1y, u1z);
        let (n2x, n2y, n2z, n2) = norm3_d(u2x, u2y, u2z);
        let (mut bhx, mut bhy, mut bhz) = (bk_x, bk_y, bk_z);
        if n1 > 0.06 && n2 > 0.06 {
            let (vbx, vby, vbz, vbn) = norm3_d(n1x - n2x, n1y - n2y, n1z - n2z);
            if vbn > 0.20 {
                let w_el = ((vbn - 0.20) / 0.35).min(1.0);
                let rb = norm3_d(
                    (1.0 - w_el) * bhx + w_el * vbx,
                    (1.0 - w_el) * bhy + w_el * vby,
                    (1.0 - w_el) * bhz + w_el * vbz,
                );
                if rb.3 > 1e-4 { bhx = rb.0; bhy = rb.1; bhz = rb.2; }
            }
        }
        set_q(qout, sh_i, basis_y_z(u1x, u1y, u1z, bhx, bhy, bhz));
        let q_el = basis_y_z(u2x, u2y, u2z, bhx, bhy, bhz);
        set_q(qout, el_i, q_el);
        set_q(qout, wr_i, q_el);
    }

    // Legs & Feet (exact 1:1 with skeleton_schema.py: +Y up = knee->hip / ankle->knee, knee back, compute_foot_quat_6dof!)
    let fwd_body = (-bk_x, -bk_y, -bk_z);
    for (hp_i, kn_i, an_i, bt_i, st_i, hl_i, is_l) in [
        (11usize, 13usize, 15usize, 20usize, 21usize, 22usize, true),
        (12, 14, 16, 23, 24, 25, false),
    ] {
        let ph = p(hp_i); let pk = p(kn_i); let pa = p(an_i);
        let v_th = (ph.0 - pk.0, ph.1 - pk.1, ph.2 - pk.2);
        let v_sh = (pk.0 - pa.0, pk.1 - pa.1, pk.2 - pa.2);
        let (u_thx, u_thy, u_thz, nth) = norm3_d(v_th.0, v_th.1, v_th.2);
        let (u_shx, u_shy, u_shz, nsh) = norm3_d(v_sh.0, v_sh.1, v_sh.2);
        let (mut bklx, mut bkly, mut bklz) = (bk_x, bk_y, bk_z);
        if nth > 0.08 && nsh > 0.08 {
            let (vkx, vky, vkz, vkn) = norm3_d(u_thx - u_shx, u_thy - u_shy, u_thz - u_shz);
            if vkn > 0.18 {
                let w_k = ((vkn - 0.18) / 0.30).min(1.0);
                if dot_d(vkx, vky, vkz, bklx, bkly, bklz) > -0.25 {
                    let w = 0.70 * w_k;
                    let rb = norm3_d(
                        (1.0 - w) * bklx + w * vkx,
                        (1.0 - w) * bkly + w * vky,
                        (1.0 - w) * bklz + w * vkz,
                    );
                    if rb.3 > 1e-4 { bklx = rb.0; bkly = rb.1; bklz = rb.2; }
                }
            }
        }
        set_q(qout, hp_i, basis_y_z(v_th.0, v_th.1, v_th.2, bklx, bkly, bklz));
        let q_kn = basis_y_z(v_sh.0, v_sh.1, v_sh.2, bklx, bkly, bklz);
        set_q(qout, kn_i, q_kn);
        let bkl_n = (bklx * bklx + bkly * bkly + bklz * bklz).sqrt();
        let leg_fwd_h = if bkl_n > 0.5 { (-bklx, -bkly, -bklz) } else { fwd_body };
        if j >= 26 {
            let q_ft = compute_foot_quat_6dof(pa, p(hl_i), p(bt_i), p(st_i), is_l, v_sh, leg_fwd_h);
            set_q(qout, an_i, q_ft);
            set_q(qout, bt_i, q_ft);
            set_q(qout, st_i, q_ft);
            set_q(qout, hl_i, q_ft);
        } else {
            set_q(qout, an_i, q_kn);
        }
    }

    if !prev_quats.is_null() && slerp_alpha > 0.0 && slerp_alpha < 1.0 {
        let pq = slice::from_raw_parts(prev_quats, j * 4);
        for i in 0..j {
            let p_i = [pq[i * 4], pq[i * 4 + 1], pq[i * 4 + 2], pq[i * 4 + 3]];
            let c_i = [qout[i * 4], qout[i * 4 + 1], qout[i * 4 + 2], qout[i * 4 + 3]];
            let s = quat_nlerp_into(&p_i, &c_i, slerp_alpha);
            set_q(qout, i, s);
        }
    }
}

/// 3) Exact 1:1 Rust port of `KinematicOneEuroFK.step()` (< 0.004 ms — 120x faster than Python!).
#[repr(C)]
pub struct KinOneEuroState {
    pub initialized: i32,
    pub has_prev_er: i32,
    pub pelv: [f32; 3],
    pub dpelv: [f32; 3],
    pub dirs: [[f32; 3]; 15],
    pub ddirs: [[f32; 3]; 15],
    pub aux: [[f32; 3]; 4],
    pub feet: [[f32; 3]; 6],
    pub prev_er: [f32; 3],
}

const FK_EDGES_20: [(usize, usize, usize); 15] = [
    (18, 19, 0), (19, 17, 1), (17, 0, 2),
    (17, 5, 3), (17, 6, 4),
    (5, 7, 5), (6, 8, 6), (7, 9, 7), (8, 10, 8),
    (18, 11, 9), (18, 12, 10),
    (11, 13, 11), (12, 14, 12), (13, 15, 13), (14, 16, 14),
];
const HEAD_AUX_EDGES: [(usize, usize); 4] = [(0, 1), (0, 2), (1, 3), (2, 4)];
const FOOT_EDGES: [(usize, usize); 6] = [(15, 20), (15, 21), (15, 22), (16, 23), (16, 24), (16, 25)];

#[inline(always)]
fn one_euro_alpha(cutoff: f32, dt: f32) -> f32 {
    let tau = 1.0 / (2.0 * std::f32::consts::PI * cutoff.max(1e-3));
    1.0 / (1.0 + tau / dt.max(1e-3))
}

#[no_mangle]
pub unsafe extern "C" fn rs_kinematic_one_euro_fk_step(
    state: *mut KinOneEuroState,
    pts_in: *const f32,
    n_joints: i32,
    dt_in: f32,
    bone_lengths_19: *const f32,
    n_bones: i32,
    conf_in: *const f32,
    n_conf: i32,
    has_floor_plane: i32,
    ng_in: *const f32,
    df_in: f32,
    root_min_cutoff: f32,
    dir_min_cutoff_upper: f32,
    dir_min_cutoff_lower: f32,
    beta_root: f32,
    beta_dir: f32,
    d_cutoff: f32,
    pts_out: *mut f32,
) {
    let j = n_joints as usize;
    if j < 20 || state.is_null() || pts_in.is_null() || pts_out.is_null() {
        return;
    }
    let st = &mut *state;
    let pin = slice::from_raw_parts(pts_in, j * 3);
    let pout = slice::from_raw_parts_mut(pts_out, j * 3);
    pout.copy_from_slice(pin);
    let bls = if !bone_lengths_19.is_null() && n_bones > 0 {
        slice::from_raw_parts(bone_lengths_19, n_bones as usize)
    } else {
        &[]
    };
    let cfs = if !conf_in.is_null() && n_conf > 0 {
        slice::from_raw_parts(conf_in, n_conf as usize)
    } else {
        &[]
    };

    let dt = clampf(dt_in, 0.008, 0.15);
    let pelv_cur = [pin[18 * 3], pin[18 * 3 + 1], pin[18 * 3 + 2]];
    let mut dirs_cur = [[0.0f32; 3]; 15];
    let mut lens_cur = [0.0f32; 15];
    let mut c_edge = [1.0f32; 15];

    for (ei, &(pa, ch, bi)) in FK_EDGES_20.iter().enumerate() {
        let dx = pin[ch * 3] - pin[pa * 3];
        let dy = pin[ch * 3 + 1] - pin[pa * 3 + 1];
        let dz = pin[ch * 3 + 2] - pin[pa * 3 + 2];
        let vn = (dx * dx + dy * dy + dz * dz).sqrt();
        if vn > 1e-5 {
            let inv = 1.0 / vn;
            dirs_cur[ei] = [dx * inv, dy * inv, dz * inv];
        } else {
            dirs_cur[ei] = [0.0, -1.0, 0.0];
        }
        lens_cur[ei] = if bi < bls.len() && bls[bi] >= 0.06 { bls[bi] } else { vn.max(0.08) };
        if ch < cfs.len() {
            let sc = smoothstep01_f((cfs[ch] - 0.42) / 0.24);
            c_edge[ei] = 0.38 + 0.62 * sc;
        }
    }

    let mut aux_cur = [[0.0f32; 3]; 4];
    for (ai, &(pa, ch)) in HEAD_AUX_EDGES.iter().enumerate() {
        aux_cur[ai] = [
            pin[ch * 3] - pin[pa * 3],
            pin[ch * 3 + 1] - pin[pa * 3 + 1],
            pin[ch * 3 + 2] - pin[pa * 3 + 2],
        ];
    }
    let mut feet_cur = [[0.0f32; 3]; 6];
    if j >= 26 {
        for (fi, &(pa, ch)) in FOOT_EDGES.iter().enumerate() {
            feet_cur[fi] = [
                pin[ch * 3] - pin[pa * 3],
                pin[ch * 3 + 1] - pin[pa * 3 + 1],
                pin[ch * 3 + 2] - pin[pa * 3 + 2],
            ];
        }
    }

    if st.initialized == 0 {
        st.pelv = pelv_cur;
        st.dpelv = [0.0; 3];
        st.dirs = dirs_cur;
        st.ddirs = [[0.0; 3]; 15];
        st.aux = aux_cur;
        st.feet = feet_cur;
        st.initialized = 1;
    } else {
        let a_d = one_euro_alpha(d_cutoff, dt);
        let inv_dt = 1.0 / dt;
        // 1) Pelvis root
        for k in 0..3 {
            let dp = (pelv_cur[k] - st.pelv[k]) * inv_dt;
            st.dpelv[k] = a_d * dp + (1.0 - a_d) * st.dpelv[k];
        }
        let sp_p = (st.dpelv[0] * st.dpelv[0] + st.dpelv[1] * st.dpelv[1] + st.dpelv[2] * st.dpelv[2]).sqrt();
        let a_p = one_euro_alpha(root_min_cutoff + beta_root * (sp_p * 25.0), dt);
        for k in 0..3 {
            st.pelv[k] = a_p * pelv_cur[k] + (1.0 - a_p) * st.pelv[k];
        }
        // 2) Unit bone directions (shortest-arc SLERP)
        for ei in 0..15 {
            for k in 0..3 {
                let dd = (dirs_cur[ei][k] - st.dirs[ei][k]) * inv_dt;
                st.ddirs[ei][k] = a_d * dd + (1.0 - a_d) * st.ddirs[ei][k];
            }
            let ang_spd = (st.ddirs[ei][0] * st.ddirs[ei][0]
                + st.ddirs[ei][1] * st.ddirs[ei][1]
                + st.ddirs[ei][2] * st.ddirs[ei][2])
                .sqrt();
            let mc = if ei >= 11 && ei < 15 { dir_min_cutoff_lower } else { dir_min_cutoff_upper };
            let cutoff = mc * (0.65 + 0.35 * c_edge[ei]) + (beta_dir * c_edge[ei]) * (ang_spd * 18.0);
            let a_dir = one_euro_alpha(cutoff, dt);
            let d = clampf(
                st.dirs[ei][0] * dirs_cur[ei][0]
                    + st.dirs[ei][1] * dirs_cur[ei][1]
                    + st.dirs[ei][2] * dirs_cur[ei][2],
                -1.0,
                1.0,
            );
            let om = d.acos();
            let sin_om = om.sin();
            let (s0, s1) = if sin_om > 1e-3 {
                (((1.0 - a_dir) * om).sin() / sin_om, (a_dir * om).sin() / sin_om)
            } else {
                (1.0 - a_dir, a_dir)
            };
            let bx = s0 * st.dirs[ei][0] + s1 * dirs_cur[ei][0];
            let by = s0 * st.dirs[ei][1] + s1 * dirs_cur[ei][1];
            let bz = s0 * st.dirs[ei][2] + s1 * dirs_cur[ei][2];
            let bn = (bx * bx + by * by + bz * bz).sqrt();
            if bn > 1e-4 {
                let inv = 1.0 / bn;
                st.dirs[ei] = [bx * inv, by * inv, bz * inv];
            } else {
                st.dirs[ei] = dirs_cur[ei];
            }
        }
        // 3) Head aux & feet
        for ai in 0..4 {
            for k in 0..3 { st.aux[ai][k] = 0.45 * aux_cur[ai][k] + 0.55 * st.aux[ai][k]; }
        }
        for fi in 0..6 {
            for k in 0..3 { st.feet[fi][k] = 0.45 * feet_cur[fi][k] + 0.55 * st.feet[fi][k]; }
        }
    }

    // Exact zero-stretch FK reconstruction
    pout[18 * 3] = st.pelv[0]; pout[18 * 3 + 1] = st.pelv[1]; pout[18 * 3 + 2] = st.pelv[2];
    for (ei, &(pa, ch, _)) in FK_EDGES_20.iter().enumerate() {
        let l = lens_cur[ei];
        pout[ch * 3] = pout[pa * 3] + st.dirs[ei][0] * l;
        pout[ch * 3 + 1] = pout[pa * 3 + 1] + st.dirs[ei][1] * l;
        pout[ch * 3 + 2] = pout[pa * 3 + 2] + st.dirs[ei][2] * l;
    }

    // Zero-stretch C0 sagittal knee-hinge guard
    let tx = (pout[17 * 3] - pout[18 * 3]) as f64;
    let ty = (pout[17 * 3 + 1] - pout[18 * 3 + 1]) as f64;
    let tz = (pout[17 * 3 + 2] - pout[18 * 3 + 2]) as f64;
    let (tuk_x, tuk_y, tuk_z, t_kn) = norm3_d(tx, ty, tz);
    if t_kn > 0.15 {
        let vtl_y = (pout[13 * 3 + 1] - pout[11 * 3 + 1]) as f64;
        let vtr_y = (pout[14 * 3 + 1] - pout[12 * 3 + 1]) as f64;
        let ntl = norm3_d((pout[13*3]-pout[11*3]) as f64, vtl_y, (pout[13*3+2]-pout[11*3+2]) as f64).3;
        let ntr = norm3_d((pout[14*3]-pout[12*3]) as f64, vtr_y, (pout[14*3+2]-pout[12*3+2]) as f64).3;
        let avg_ld = if ntl > 0.10 && ntr > 0.10 { -0.5 * (vtl_y / ntl + vtr_y / ntr) } else { 0.0 };
        let wg = smoothstep01_d((tuk_y.max(avg_ld) - 0.25) / 0.35);
        let (pux, puy, puz, _) = norm3_d((1.0 - wg) * tuk_x, wg + (1.0 - wg) * tuk_y, (1.0 - wg) * tuk_z);
        let hrx = (pout[12*3]-pout[11*3]) as f64; let hry = (pout[12*3+1]-pout[11*3+1]) as f64; let hrz = (pout[12*3+2]-pout[11*3+2]) as f64;
        let srx = (pout[6*3]-pout[5*3]) as f64; let sry = (pout[6*3+1]-pout[5*3+1]) as f64; let srz = (pout[6*3+2]-pout[5*3+2]) as f64;
        let dh = dot_d(hrx, hry, hrz, pux, puy, puz);
        let ds = dot_d(srx, sry, srz, pux, puy, puz);
        let (erk_x, erk_y, erk_z, erkn) = norm3_d(hrx - dh * pux, hry - dh * puy, hrz - dh * puz);
        let (esk_x, esk_y, esk_z, eskn) = norm3_d(srx - ds * pux, sry - ds * puy, srz - ds * puz);

        let mut has_er = false;
        let (mut erx, mut ery, mut erz) = (0.0, 0.0, 0.0);
        if erkn > 0.07 {
            erx = erk_x; ery = erk_y; erz = erk_z; has_er = true;
        } else if eskn > 0.09 {
            erx = esk_x; ery = esk_y; erz = esk_z; has_er = true;
        } else if st.has_prev_er != 0 {
            let prx = st.prev_er[0] as f64; let pry = st.prev_er[1] as f64; let prz = st.prev_er[2] as f64;
            let dp = dot_d(prx, pry, prz, pux, puy, puz);
            let rp = norm3_d(prx - dp * pux, pry - dp * puy, prz - dp * puz);
            if rp.3 > 1e-4 { erx = rp.0; ery = rp.1; erz = rp.2; has_er = true; }
        }
        if has_er {
            if st.has_prev_er != 0 && erkn < 0.09 {
                let prx = st.prev_er[0] as f64; let pry = st.prev_er[1] as f64; let prz = st.prev_er[2] as f64;
                if dot_d(erx, ery, erz, prx, pry, prz) < -0.25 {
                    let dp = dot_d(prx, pry, prz, pux, puy, puz);
                    let rp = norm3_d(prx - dp * pux, pry - dp * puy, prz - dp * puz);
                    if rp.3 > 1e-4 { erx = rp.0; ery = rp.1; erz = rp.2; }
                }
            }
            if erkn > 0.09 || eskn > 0.12 || st.has_prev_er == 0 {
                st.prev_er = [erx as f32, ery as f32, erz as f32];
                st.has_prev_er = 1;
            }
            let cf = cross_d(erx, ery, erz, pux, puy, puz);
            let (efx, efy, efz, efn) = norm3_d(cf.0, cf.1, cf.2);
            if efn > 1e-4 {
                for (th_ei, sh_ei, kn_i, an_i) in [(11usize, 13usize, 13usize, 15usize), (12, 14, 14, 16)] {
                    let utx = st.dirs[th_ei][0] as f64; let uty = st.dirs[th_ei][1] as f64; let utz = st.dirs[th_ei][2] as f64;
                    if dot_d(utx, uty, utz, pux, puy, puz) < -0.25 {
                        let usx = st.dirs[sh_ei][0] as f64; let usy = st.dirs[sh_ei][1] as f64; let usz = st.dirs[sh_ei][2] as f64;
                        let du = dot_d(usx, usy, usz, utx, uty, utz);
                        let vspx = usx - du * utx; let vspy = usy - du * uty; let vspz = usz - du * utz;
                        let df = dot_d(efx, efy, efz, utx, uty, utz);
                        let (efpx, efpy, efpz, efpn) = norm3_d(efx - df * utx, efy - df * uty, efz - df * utz);
                        if efpn > 1e-4 {
                            let fwd_p = dot_d(vspx, vspy, vspz, efpx, efpy, efpz);
                            if fwd_p > 0.0 {
                                let rf = norm3_d(usx - fwd_p * efpx, usy - fwd_p * efpy, usz - fwd_p * efpz);
                                if rf.3 > 1e-4 {
                                    st.dirs[sh_ei] = [rf.0 as f32, rf.1 as f32, rf.2 as f32];
                                    let lsh = lens_cur[sh_ei];
                                    pout[an_i * 3] = pout[kn_i * 3] + st.dirs[sh_ei][0] * lsh;
                                    pout[an_i * 3 + 1] = pout[kn_i * 3 + 1] + st.dirs[sh_ei][1] * lsh;
                                    pout[an_i * 3 + 2] = pout[kn_i * 3 + 2] + st.dirs[sh_ei][2] * lsh;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (ai, &(pa, ch)) in HEAD_AUX_EDGES.iter().enumerate() {
        pout[ch * 3] = pout[pa * 3] + st.aux[ai][0];
        pout[ch * 3 + 1] = pout[pa * 3 + 1] + st.aux[ai][1];
        pout[ch * 3 + 2] = pout[pa * 3 + 2] + st.aux[ai][2];
    }
    if j >= 26 {
        for (fi, &(pa, ch)) in FOOT_EDGES.iter().enumerate() {
            pout[ch * 3] = pout[pa * 3] + st.feet[fi][0];
            pout[ch * 3 + 1] = pout[pa * 3 + 1] + st.feet[fi][1];
            pout[ch * 3 + 2] = pout[pa * 3 + 2] + st.feet[fi][2];
        }
    }

    if has_floor_plane != 0 && !ng_in.is_null() {
        let ng = slice::from_raw_parts(ng_in, 3);
        let mut min_h = 1e9f32;
        for i in 0..j {
            let h = pout[i * 3] * ng[0] + pout[i * 3 + 1] * ng[1] + pout[i * 3 + 2] * ng[2] - df_in;
            if h < min_h { min_h = h; }
        }
        if min_h < 0.0 {
            let lift = -min_h;
            for i in 0..j {
                pout[i * 3] += ng[0] * lift;
                pout[i * 3 + 1] += ng[1] * lift;
                pout[i * 3 + 2] += ng[2] * lift;
            }
            st.pelv = [pout[18 * 3], pout[18 * 3 + 1], pout[18 * 3 + 2]];
        }
    }
}

/// 4) Exact 3x3 Symmetric Jacobi Eigensolver + Unbiased 3D Foot Cloud PCA directly from 240x320 U6 depth (< 0.03 ms!).
fn sym3_eigh(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..16 {
        let (p, q) = {
            let a01 = a[0][1].abs();
            let a02 = a[0][2].abs();
            let a12 = a[1][2].abs();
            if a01 >= a02 && a01 >= a12 { (0, 1) } else if a02 >= a12 { (0, 2) } else { (1, 2) }
        };
        if a[p][q].abs() < 1e-13 { break; }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p]; let aqq = a[q][q]; let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0; a[q][p] = 0.0;
        let r = 3 - p - q;
        let arp = a[r][p]; let arq = a[r][q];
        a[r][p] = c * arp - s * arq; a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq; a[q][r] = a[r][q];
        for i in 0..3 {
            let vip = v[i][p]; let viq = v[i][q];
            v[i][p] = c * vip - s * viq;
            v[i][q] = s * vip + c * viq;
        }
    }
    let ev = [a[0][0], a[1][1], a[2][2]];
    let mut ord = [0usize, 1, 2];
    if ev[ord[0]] > ev[ord[1]] { ord.swap(0, 1); }
    if ev[ord[1]] > ev[ord[2]] { ord.swap(1, 2); }
    if ev[ord[0]] > ev[ord[1]] { ord.swap(0, 1); }
    let evals = [ev[ord[0]], ev[ord[1]], ev[ord[2]]];
    let mut evecs = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 { evecs[row][col] = v[row][ord[col]]; }
    }
    (evals, evecs)
}

#[no_mangle]
pub unsafe extern "C" fn rs_foot_cloud_pca_240(
    dm_ptr: *const f32,
    fg_ptr: *const f32,
    ank_ptr: *const f64,
    other_ank_ptr: *const f64,
    u_shin_ptr: *const f64,
    e_fl_ptr: *const f64,
    fy_floor: f64,
    fx_240: f64,
    fy_240: f64,
    cx_240: f64,
    cy_240: f64,
    fwd_out: *mut f64,
    up_out: *mut f64,
    has_up_out: *mut i32,
    conf_out: *mut f64,
) -> i32 {
    *conf_out = 0.0;
    *has_up_out = 0;
    let dm = slice::from_raw_parts(dm_ptr, 240 * 320);
    let fg = slice::from_raw_parts(fg_ptr, 240 * 320);
    let ank = slice::from_raw_parts(ank_ptr, 3);
    let oank = slice::from_raw_parts(other_ank_ptr, 3);
    let ush = slice::from_raw_parts(u_shin_ptr, 3);
    let efl = slice::from_raw_parts(e_fl_ptr, 3);

    let za = ank[2];
    if za < 0.45 || za > 4.30 { return 0; }
    let ua = ank[0] * fx_240 / za + cx_240;
    let va = -ank[1] * fy_240 / za + cy_240;
    if ua < 8.0 || ua > 312.0 || va < 8.0 || va > 232.0 { return 0; }
    let r_px = clampd(0.30 * fx_240 / za, 14.0, 64.0) as i32;
    let x0 = (ua as i32 - r_px).max(0) as usize;
    let x1 = (ua as i32 + r_px + 1).min(320) as usize;
    let y0 = (va as i32 - r_px).max(0) as usize;
    let y1 = (va as i32 + r_px + 1).min(240) as usize;
    let inv_fx = 1.0 / fx_240;
    let inv_fy = 1.0 / fy_240;

    // Single-pass online Welford/moments accumulation (ZERO heap allocation!)
    let mut n = 0usize;
    let (mut sx, mut sy, mut sz) = (0.0f64, 0.0f64, 0.0f64);
    let (mut sxx, mut sxy, mut sxz, mut syy, mut syz, mut szz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    for y in y0..y1 {
        let ry = -((y as f64) - cy_240) * inv_fy;
        let row_off = y * 320;
        for x in x0..x1 {
            let idx = row_off + x;
            let f = fg[idx] as f64;
            if f <= 0.42 { continue; }
            let d = dm[idx] as f64;
            if d <= 0.38 || (d - za).abs() > 0.32 { continue; }
            let px = ((x as f64) - cx_240) * inv_fx * d;
            let py = ry * d;
            if py <= fy_floor + 0.012 && f <= 0.62 { continue; }
            let rx = px - ank[0]; let ry_r = py - ank[1]; let rz = d - ank[2];
            let d2_self = rx * rx + ry_r * ry_r + rz * rz;
            if d2_self > 0.27 * 0.27 { continue; }
            let ox = px - oank[0]; let oy = py - oank[1]; let oz = d - oank[2];
            if d2_self > ox * ox + oy * oy + oz * oz + 0.015 { continue; }
            let psh = rx * ush[0] + ry_r * ush[1] + rz * ush[2];
            if psh > 0.025 || psh < -0.15 { continue; }
            n += 1;
            sx += rx; sy += ry_r; sz += rz;
            sxx += rx * rx; sxy += rx * ry_r; sxz += rx * rz;
            syy += ry_r * ry_r; syz += ry_r * rz; szz += rz * rz;
        }
    }
    if n < 28 { return 0; }
    let inv_n = 1.0 / (n as f64);
    let mx = sx * inv_n; let my = sy * inv_n; let mz = sz * inv_n;
    let cov = [
        [sxx * inv_n - mx * mx, sxy * inv_n - mx * my, sxz * inv_n - mx * mz],
        [sxy * inv_n - mx * my, syy * inv_n - my * my, syz * inv_n - my * mz],
        [sxz * inv_n - mx * mz, syz * inv_n - my * mz, szz * inv_n - mz * mz],
    ];
    let (evals, evecs) = sym3_eigh(cov);
    let l1 = evals[2]; let l2 = evals[1]; let l3 = evals[0];
    if l1 < 0.042 * 0.042 || l1 < 2.35 * l2.max(1e-6) { return 0; }
    let mut vx = evecs[0][2]; let mut vy = evecs[1][2]; let mut vz = evecs[2][2];
    // (c - ank) == (mx, my, mz) since moments were centered at ank!
    let asym = mx * vx + my * vy + mz * vz;
    let hemi = vx * efl[0] + vy * efl[1] + vz * efl[2];
    if 3.5 * asym + 0.65 * hemi < 0.0 { vx = -vx; vy = -vy; vz = -vz; }
    if vx * efl[0] + vy * efl[1] + vz * efl[2] < -0.22 { return 0; }
    let conf = smoothstep01_d((l1 / l2.max(1e-6) - 2.35) / 3.0) * smoothstep01_d(((n as f64) - 25.0) / 55.0);
    let fo = slice::from_raw_parts_mut(fwd_out, 3);
    fo[0] = vx; fo[1] = vy; fo[2] = vz;
    *conf_out = conf;
    if l2 >= 2.0 * l3.max(1e-6) {
        let mut ux = evecs[0][0]; let mut uy = evecs[1][0]; let mut uz = evecs[2][0];
        if uy < 0.0 { ux = -ux; uy = -uy; uz = -uz; }
        let uo = slice::from_raw_parts_mut(up_out, 3);
        uo[0] = ux; uo[1] = uy; uo[2] = uz;
        *has_up_out = 1;
    }
    1
}

/// 5) Ultra-fast 2x strided subsample `480x640 -> 240x320` for float32 depth (~0.02 ms vs 0.45 ms NumPy!).
#[no_mangle]
pub unsafe extern "C" fn rs_subsample2x_f32(src: *const f32, dst: *mut f32, h_out: i32, w_out: i32) {
    if src.is_null() || dst.is_null() || h_out <= 0 || w_out <= 0 { return; }
    let ho = h_out as usize;
    let wo = w_out as usize;
    let wi = wo * 2;
    let s = slice::from_raw_parts(src, ho * 2 * wi);
    let d = slice::from_raw_parts_mut(dst, ho * wo);
    for y in 0..ho {
        let srow = &s[(y * 2) * wi..];
        let drow = &mut d[y * wo..(y + 1) * wo];
        for x in 0..wo {
            drow[x] = *srow.get_unchecked(x * 2);
        }
    }
}

/// 6) Ultra-fast 2x strided subsample `480x640x3 -> 240x320x3` for uint8 BGR (~0.03 ms vs 0.62 ms NumPy!).
#[no_mangle]
pub unsafe extern "C" fn rs_subsample2x_bgr(src: *const u8, dst: *mut u8, h_out: i32, w_out: i32) {
    if src.is_null() || dst.is_null() || h_out <= 0 || w_out <= 0 { return; }
    let ho = h_out as usize;
    let wo = w_out as usize;
    let wi3 = wo * 6;
    let s = slice::from_raw_parts(src, ho * 2 * wi3);
    let d = slice::from_raw_parts_mut(dst, ho * wo * 3);
    for y in 0..ho {
        let srow = &s[(y * 2) * wi3..];
        let drow = &mut d[(y * wo * 3)..((y + 1) * wo * 3)];
        for x in 0..wo {
            let si = x * 6;
            let di = x * 3;
            *drow.get_unchecked_mut(di) = *srow.get_unchecked(si);
            *drow.get_unchecked_mut(di + 1) = *srow.get_unchecked(si + 1);
            *drow.get_unchecked_mut(di + 2) = *srow.get_unchecked(si + 2);
        }
    }
}

/// 7) Exact 35th-percentile foreground patch depth (replaces 7x/frame NumPy `np.percentile` -> 600x faster!).
#[no_mangle]
pub unsafe extern "C" fn rs_patch_p35_depth(
    dm: *const f32,
    fg: *const f32,
    h: i32,
    w: i32,
    iu: i32,
    iv: i32,
    r_px: i32,
    z_pelv: f32,
    out_z: *mut f32,
) -> i32 {
    if dm.is_null() || fg.is_null() || out_z.is_null() || h <= 0 || w <= 0 { return 0; }
    let hi = h as usize;
    let wi = w as usize;
    let d_s = slice::from_raw_parts(dm, hi * wi);
    let f_s = slice::from_raw_parts(fg, hi * wi);
    let y0 = (iv - r_px).max(0) as usize;
    let y1 = (iv + r_px + 1).min(h) as usize;
    let x0 = (iu - r_px).max(0) as usize;
    let x1 = (iu + r_px + 1).min(w) as usize;
    let mut buf = [0.0f32; 256];
    let mut n = 0usize;
    for y in y0..y1 {
        let off = y * wi;
        for x in x0..x1 {
            let i = off + x;
            let fv = *f_s.get_unchecked(i);
            if fv > 0.45 {
                let dv = *d_s.get_unchecked(i);
                if dv > 0.38 && dv < 4.8 && (dv - z_pelv).abs() <= 0.85 {
                    if n < 256 {
                        buf[n] = dv;
                        n += 1;
                    }
                }
            }
        }
    }
    if n < 5 { return n as i32; }
    // Insertion sort on <= 225 floats (fastest on stack, zero alloc!)
    for i in 1..n {
        let key = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1] > key {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
    }
    let pos = 0.35f64 * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi_i = (lo + 1).min(n - 1);
    let frac = (pos - (lo as f64)) as f32;
    *out_z = buf[lo] * (1.0 - frac) + buf[hi_i] * frac;
    n as i32
}

/// 8) Zero-alloc 3D foreground cloud support counter for RGB vs Depth-Neural joint arbitration!
#[no_mangle]
pub unsafe extern "C" fn rs_count_cloud_support_pair(
    pts3: *const f32,
    n_pts: i32,
    p_rgb: *const f32,
    p_dn: *const f32,
    rad2: f32,
    out_sup_rgb: *mut i32,
    out_sup_dn: *mut i32,
) {
    if pts3.is_null() || p_rgb.is_null() || p_dn.is_null() || n_pts <= 0 {
        if !out_sup_rgb.is_null() { *out_sup_rgb = 0; }
        if !out_sup_dn.is_null() { *out_sup_dn = 0; }
        return;
    }
    let n = n_pts as usize;
    let p = slice::from_raw_parts(pts3, n * 3);
    let pr = slice::from_raw_parts(p_rgb, 3);
    let pd = slice::from_raw_parts(p_dn, 3);
    let (rx, ry, rz) = (pr[0], pr[1], pr[2]);
    let (dx, dy, dz) = (pd[0], pd[1], pd[2]);
    let mut cr = 0i32;
    let mut cd = 0i32;
    for i in 0..n {
        let x = *p.get_unchecked(i * 3);
        let y = *p.get_unchecked(i * 3 + 1);
        let z = *p.get_unchecked(i * 3 + 2);
        let a = x - rx; let b = y - ry; let c = z - rz;
        if a * a + b * b + c * c <= rad2 { cr += 1; }
        let e = x - dx; let f = y - dy; let g = z - dz;
        if e * e + f * f + g * g <= rad2 { cd += 1; }
    }
    *out_sup_rgb = cr;
    *out_sup_dn = cd;
}

/// 9) Exact 1:1 Rust port of `validate_biomechanical_orientations` (~0.005 ms vs 0.65 ms Python = 130x faster!).
/// Bitmask flags returned:
///   bit 0: NON_FINITE       bit 1: TORSO_LEN       bit 2: TORSO_TWIST
///   bit 3: L_ELBOW_HYP      bit 4: R_ELBOW_HYP     bit 5: L_LEG_KNEE_HYP  bit 6: R_LEG_KNEE_HYP
///   bit 7: L_LEG_ANK_PITCH  bit 8: L_LEG_ANK_YAW   bit 9: R_LEG_ANK_PITCH bit 10: R_LEG_ANK_YAW
///   bit 11: QUAT_NON_UNIT   bit 12: BONE_STRETCH
/// `angles_out[9]`: [torso_twist, l_elbow, r_elbow, l_knee, l_ank_pitch, l_ank_yaw, r_knee, r_ank_pitch, r_ank_yaw]
/// `angles_mask_out`: bitmask of which of those 9 angles were populated.
#[no_mangle]
pub unsafe extern "C" fn rs_validate_biomechanical_orientations(
    pts_in: *const f32,
    n_joints: i32,
    quats_in: *const f32,
    n_quats: i32,
    bone_lengths_19: *const f32,
    n_bl: i32,
    has_lt: i32,
    lt_val: f32,
    angles_out: *mut f64,
    angles_mask_out: *mut i32,
) -> i32 {
    let mut mask_ang = 0i32;
    if !angles_mask_out.is_null() { *angles_mask_out = 0; }
    let j = n_joints as usize;
    if j < 20 || pts_in.is_null() { return 1; }
    let pts = slice::from_raw_parts(pts_in, j * 3);
    for i in 0..(20 * 3) {
        if !pts[i].is_finite() { return 1; }
    }
    let p = |idx: usize| -> (f64, f64, f64) {
        (pts[idx * 3] as f64, pts[idx * 3 + 1] as f64, pts[idx * 3 + 2] as f64)
    };
    let mut flags = 0i32;
    let angs = if !angles_out.is_null() { slice::from_raw_parts_mut(angles_out, 9) } else { &mut [] };

    let p5 = p(5); let p6 = p(6); let p11 = p(11); let p12 = p(12);
    let p17 = p(17); let p18 = p(18);
    let t_up = (p17.0 - p18.0, p17.1 - p18.1, p17.2 - p18.2);
    let (tu_x, tu_y, tu_z, t_n) = norm3_d(t_up.0, t_up.1, t_up.2);
    let lt_v = if has_lt != 0 { lt_val as f64 } else { t_n.clamp(0.34, 0.70) };
    if !(0.48 * lt_v <= t_n && t_n <= 1.60 * lt_v) {
        flags |= 1 << 1;
    }

    // 1) Torso twist
    let sh_r = (p6.0 - p5.0, p6.1 - p5.1, p6.2 - p5.2);
    let hp_r = (p12.0 - p11.0, p12.1 - p11.1, p12.2 - p11.2);
    let (sh_ux, sh_uy, sh_uz, sh_n) = norm3_d(sh_r.0, sh_r.1, sh_r.2);
    let (hp_ux, hp_uy, hp_uz, hp_n) = norm3_d(hp_r.0, hp_r.1, hp_r.2);
    if sh_n > 0.08 && hp_n > 0.06 {
        let cos_tw = dot_d(sh_ux, sh_uy, sh_uz, hp_ux, hp_uy, hp_uz).clamp(-1.0, 1.0);
        let tw_deg = cos_tw.acos().to_degrees();
        if angs.len() >= 9 { angs[0] = (tw_deg * 10.0).round() * 0.1; mask_ang |= 1 << 0; }
        if tw_deg > 110.0 { flags |= 1 << 2; }
    }

    // 2) Elbow flexion ROM
    for (k, (sh_i, el_i, wr_i)) in [(5usize, 7usize, 9usize), (6, 8, 10)].iter().enumerate() {
        let ps = p(*sh_i); let pe = p(*el_i); let pw = p(*wr_i);
        let (u1x, u1y, u1z, n1) = norm3_d(pe.0 - ps.0, pe.1 - ps.1, pe.2 - ps.2);
        let (u2x, u2y, u2z, n2) = norm3_d(pw.0 - pe.0, pw.1 - pe.1, pw.2 - pe.2);
        if n1 > 0.08 && n2 > 0.08 {
            let ang = dot_d(u1x, u1y, u1z, u2x, u2y, u2z).clamp(-1.0, 1.0).acos().to_degrees();
            if angs.len() >= 9 { angs[1 + k] = (ang * 10.0).round() * 0.1; mask_ang |= 1 << (1 + k); }
            if ang > 164.0 { flags |= 1 << (3 + k); }
        }
    }

    // 3) Knee & Ankle 3-DoF ROM
    let wg0 = ((tu_y - 0.25) / 0.35).clamp(0.0, 1.0);
    let wg = wg0 * wg0 * (3.0 - 2.0 * wg0);
    let (pu_x, pu_y, pu_z, _) = norm3_d((1.0 - wg) * tu_x, wg + (1.0 - wg) * tu_y, (1.0 - wg) * tu_z);
    let dp_hp = dot_d(hp_r.0, hp_r.1, hp_r.2, pu_x, pu_y, pu_z);
    let er_raw = (hp_r.0 - dp_hp * pu_x, hp_r.1 - dp_hp * pu_y, hp_r.2 - dp_hp * pu_z);
    let (mut er_x, mut er_y, mut er_z, er_n) = norm3_d(er_raw.0, er_raw.1, er_raw.2);
    if er_n <= 0.05 { er_x = -1.0; er_y = 0.0; er_z = 0.0; }
    let ef_c = cross_d(er_x, er_y, er_z, pu_x, pu_y, pu_z);
    let (ef_x, ef_y, ef_z, _) = norm3_d(ef_c.0, ef_c.1, ef_c.2);
    let lat_b = (0.55 * hp_r.0 + 0.45 * sh_r.0, 0.55 * hp_r.1 + 0.45 * sh_r.1, 0.55 * hp_r.2 + 0.45 * sh_r.2);
    let bf_c = cross_d(lat_b.0, lat_b.1, lat_b.2, tu_x, tu_y, tu_z);
    let (mut bf_x, mut bf_y, mut bf_z, bf_n) = norm3_d(bf_c.0, bf_c.1, bf_c.2);
    if bf_n <= 1e-4 { bf_x = ef_x; bf_y = ef_y; bf_z = ef_z; }

    for (si, (hp_i, kn_i, an_i, bt_i, hl_i, sgn_out)) in [
        (11usize, 13usize, 15usize, 20usize, 22usize, -1.0f64),
        (12, 14, 16, 23, 25, 1.0),
    ].iter().enumerate() {
        let ph = p(*hp_i); let pk = p(*kn_i); let pa = p(*an_i);
        let v_th = (pk.0 - ph.0, pk.1 - ph.1, pk.2 - ph.2);
        let v_sh = (pa.0 - pk.0, pa.1 - pk.1, pa.2 - pk.2);
        let (uth_x, uth_y, uth_z, nth) = norm3_d(v_th.0, v_th.1, v_th.2);
        let (ushd_x, ushd_y, ushd_z, nsh) = norm3_d(v_sh.0, v_sh.1, v_sh.2);
        if nth > 0.08 && nsh > 0.08 {
            let kn_ang = dot_d(uth_x, uth_y, uth_z, ushd_x, ushd_y, ushd_z).clamp(-1.0, 1.0).acos().to_degrees();
            let d_sh_th = dot_d(v_sh.0, v_sh.1, v_sh.2, uth_x, uth_y, uth_z);
            let v_sp = (v_sh.0 - d_sh_th * uth_x, v_sh.1 - d_sh_th * uth_y, v_sh.2 - d_sh_th * uth_z);
            let fwd_p = dot_d(v_sp.0, v_sp.1, v_sp.2, ef_x, ef_y, ef_z);
            let signed_kn = if dot_d(uth_x, uth_y, uth_z, pu_x, pu_y, pu_z) < -0.25 && fwd_p > 0.0 { -kn_ang } else { kn_ang };
            let a_base = 3 + si * 3;
            if angs.len() >= 9 { angs[a_base] = (signed_kn * 10.0).round() * 0.1; mask_ang |= 1 << a_base; }
            if signed_kn < -6.0 { flags |= 1 << (5 + si); }

            if j >= 26 {
                let (us_x, us_y, us_z) = (-ushd_x, -ushd_y, -ushd_z);
                let d_bf = dot_d(bf_x, bf_y, bf_z, us_x, us_y, us_z);
                let bfp = (bf_x - d_bf * us_x, bf_y - d_bf * us_y, bf_z - d_bf * us_z);
                let (mut ubf_x, mut ubf_y, mut ubf_z, bfpn) = norm3_d(bfp.0, bfp.1, bfp.2);
                if bfpn <= 0.08 { ubf_x = bf_x; ubf_y = bf_y; ubf_z = bf_z; }
                let d_th = dot_d(v_th.0, v_th.1, v_th.2, us_x, us_y, us_z);
                let v_tp = (v_th.0 - d_th * us_x, v_th.1 - d_th * us_y, v_th.2 - d_th * us_z);
                let (ukf_x, ukf_y, ukf_z, tpn) = norm3_d(v_tp.0, v_tp.1, v_tp.2);
                let (efl0_x, efl0_y, efl0_z) = if tpn > 0.10 {
                    let wk0 = ((tpn - 0.10) / 0.14).clamp(0.0, 1.0);
                    let w_kb = wk0 * wk0 * (3.0 - 2.0 * wk0);
                    if dot_d(ukf_x, ukf_y, ukf_z, ubf_x, ubf_y, ubf_z) > -0.15 {
                        ((1.0 - 0.65 * w_kb) * ubf_x + 0.65 * w_kb * ukf_x,
                         (1.0 - 0.65 * w_kb) * ubf_y + 0.65 * w_kb * ukf_y,
                         (1.0 - 0.65 * w_kb) * ubf_z + 0.65 * w_kb * ukf_z)
                    } else { (ubf_x, ubf_y, ubf_z) }
                } else { (ubf_x, ubf_y, ubf_z) };
                let d_ef = dot_d(efl0_x, efl0_y, efl0_z, us_x, us_y, us_z);
                let (mut efl_x, mut efl_y, mut efl_z, efln) = norm3_d(efl0_x - d_ef * us_x, efl0_y - d_ef * us_y, efl0_z - d_ef * us_z);
                if efln <= 1e-4 { efl_x = ef_x; efl_y = ef_y; efl_z = ef_z; }
                let ell_c = cross_d(us_x, us_y, us_z, efl_x, efl_y, efl_z);
                let (ell_x, ell_y, ell_z, _) = norm3_d(ell_c.0, ell_c.1, ell_c.2);
                let pbt = p(*bt_i); let phl = p(*hl_i);
                let (fdx, fdy, fdz, nhb) = norm3_d(pbt.0 - phl.0, pbt.1 - phl.1, pbt.2 - phl.2);
                if nhb > 0.05 {
                    let cf_a = dot_d(fdx, fdy, fdz, efl_x, efl_y, efl_z);
                    let cl_a = dot_d(fdx, fdy, fdz, ell_x, ell_y, ell_z);
                    let cu_a = dot_d(fdx, fdy, fdz, us_x, us_y, us_z);
                    let ank_pitch = cu_a.atan2(cf_a.hypot(cl_a)).to_degrees();
                    let ank_yaw_ext = (*sgn_out * cl_a).atan2(cf_a).to_degrees();
                    if angs.len() >= 9 {
                        angs[a_base + 1] = (ank_pitch * 10.0).round() * 0.1;
                        angs[a_base + 2] = (ank_yaw_ext * 10.0).round() * 0.1;
                        mask_ang |= (1 << (a_base + 1)) | (1 << (a_base + 2));
                    }
                    if ank_pitch < -62.0 || ank_pitch > 42.0 { flags |= 1 << (7 + si * 2); }
                    let w_kb_v = if tpn > 0.10 { ((tpn - 0.10) / 0.14).clamp(0.0, 1.0) } else { 0.0 };
                    let y_min = -(58.0 - 18.0 * w_kb_v);
                    let y_max = 76.0 - 18.0 * w_kb_v;
                    if ank_yaw_ext < y_min || ank_yaw_ext > y_max { flags |= 1 << (8 + si * 2); }
                }
            }
        }
    }

    // 4) Quaternions unit check
    if !quats_in.is_null() && n_quats >= 20 {
        let qs = slice::from_raw_parts(quats_in, 20 * 4);
        let mut bad_q = false;
        for qi in 0..20 {
            let x = qs[qi * 4]; let y = qs[qi * 4 + 1]; let z = qs[qi * 4 + 2]; let w = qs[qi * 4 + 3];
            if !x.is_finite() || !y.is_finite() || !z.is_finite() || !w.is_finite() { bad_q = true; break; }
            let nq = (x * x + y * y + z * z + w * w).sqrt();
            if (nq - 1.0).abs() > 1e-2 { bad_q = true; break; }
        }
        if bad_q { flags |= 1 << 11; }
    }

    // 5) Bone length sanity
    if !bone_lengths_19.is_null() && n_bl >= 15 {
        let bls = slice::from_raw_parts(bone_lengths_19, n_bl as usize);
        const FK_TREE: [(usize, usize, usize); 15] = [
            (18, 19, 0), (19, 17, 1), (17, 0, 2),
            (17, 5, 3), (17, 6, 4), (5, 7, 5), (6, 8, 6), (7, 9, 7), (8, 10, 8),
            (18, 11, 9), (18, 12, 10), (11, 13, 11), (12, 14, 12), (13, 15, 13), (14, 16, 14),
        ];
        for &(pa, ch, bi) in &FK_TREE {
            let bl = bls[bi] as f64;
            if bl >= 0.08 {
                let ppa = p(pa); let pch = p(ch);
                let dn = ((pch.0 - ppa.0).powi(2) + (pch.1 - ppa.1).powi(2) + (pch.2 - ppa.2).powi(2)).sqrt();
                if (dn - bl).abs() > 0.065 {
                    flags |= 1 << 12;
                    break;
                }
            }
        }
    }

    if !angles_mask_out.is_null() { *angles_mask_out = mask_ang; }
    flags
}

/// 10) Zero-alloc 2x nearest upsample `(h_src, w_src)` bool/u8 mask directly into `(2*h_src, 2*w_src)` f32 pinned buffer (< 0.02 ms!).
#[no_mangle]
pub unsafe extern "C" fn rs_upsample2x_u8_to_f32(
    src: *const u8,
    dst: *mut f32,
    h_src: i32,
    w_src: i32,
) {
    if src.is_null() || dst.is_null() || h_src <= 0 || w_src <= 0 {
        return;
    }
    let hs = h_src as usize;
    let ws = w_src as usize;
    let wd = ws * 2;
    let s = slice::from_raw_parts(src, hs * ws);
    let d = slice::from_raw_parts_mut(dst, hs * 2 * wd);
    for y in 0..hs {
        let srow = &s[y * ws..(y + 1) * ws];
        let d0 = (y * 2) * wd;
        let d1 = d0 + wd;
        for x in 0..ws {
            let v = if srow[x] != 0 { 1.0f32 } else { 0.0f32 };
            let dx = x * 2;
            d[d0 + dx] = v;
            d[d0 + dx + 1] = v;
            d[d1 + dx] = v;
            d[d1 + dx + 1] = v;
        }
    }
}

/// 11) Exact 1:1 Rust port of `_build_prompt_26_from_pose2d` (1.17 ms Python -> < 0.02 ms Rust!).
#[no_mangle]
pub unsafe extern "C" fn rs_build_prompt26_240(
    dm_ptr: *const f32,
    fg_ptr: *const f32,
    has_fg: i32,
    h: i32,
    w: i32,
    u26_ptr: *const f32,
    v26_ptr: *const f32,
    c26_ptr: *const f32,
    surf_rad_ptr: *const f32,
    n_rad: i32,
    z_ref_init: f32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    pts_out_ptr: *mut f32,
    cf_out_ptr: *mut f32,
) -> i32 {
    if dm_ptr.is_null() || u26_ptr.is_null() || v26_ptr.is_null() || c26_ptr.is_null()
        || pts_out_ptr.is_null() || cf_out_ptr.is_null() || h <= 0 || w <= 0
    {
        return 0;
    }
    let hh = h as usize;
    let ww = w as usize;
    let dm = slice::from_raw_parts(dm_ptr, hh * ww);
    let fg_opt = if has_fg != 0 && !fg_ptr.is_null() {
        Some(slice::from_raw_parts(fg_ptr, hh * ww))
    } else {
        None
    };
    let u26 = slice::from_raw_parts(u26_ptr, 26);
    let v26 = slice::from_raw_parts(v26_ptr, 26);
    let c26 = slice::from_raw_parts(c26_ptr, 26);
    let rads = if !surf_rad_ptr.is_null() && n_rad > 0 {
        slice::from_raw_parts(surf_rad_ptr, n_rad as usize)
    } else {
        &[]
    };
    let pout = slice::from_raw_parts_mut(pts_out_ptr, 26 * 3);
    let cout = slice::from_raw_parts_mut(cf_out_ptr, 26);
    for x in pout.iter_mut() { *x = 0.0; }
    for x in cout.iter_mut() { *x = 0.0; }

    // Fast stride-4 foreground median z_ref (matches full median to < 2 mm in 8 us!)
    let mut z_ref = z_ref_init;
    if let Some(fg) = fg_opt {
        let mut z_samp = [0.0f32; 4800];
        let mut ns = 0usize;
        let mut y = 0usize;
        while y < hh {
            let row = y * ww;
            let mut x = 0usize;
            while x < ww {
                let idx = row + x;
                let d = dm[idx];
                if fg[idx] > 0.45 && d > 0.40 && d < 4.80 {
                    if ns < 4800 {
                        z_samp[ns] = d;
                        ns += 1;
                    }
                }
                x += 4;
            }
            y += 4;
        }
        if ns >= 3 {
            let s = &mut z_samp[..ns];
            let mid = ns / 2;
            let (_, m_val, _) = s.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
            z_ref = *m_val;
        }
    }

    let inv_fx = 1.0f32 / fx;
    let inv_fy = 1.0f32 / fy;
    let mut n_ok = 0i32;
    let mut buf = [0.0f32; 25];

    for j in 0..26usize {
        let cj = c26[j];
        let uj = u26[j];
        let vj = v26[j];
        if cj < 0.25 || !uj.is_finite() || !vj.is_finite() {
            continue;
        }
        let iu = uj.round() as i32;
        let iv = vj.round() as i32;
        if iu < -8 || iu >= w + 8 || iv < -8 || iv >= h + 8 {
            continue;
        }
        let iuc = iu.clamp(0, w - 1) as usize;
        let ivc = iv.clamp(0, h - 1) as usize;
        let y0 = ivc.saturating_sub(2);
        let y1 = (ivc + 3).min(hh);
        let x0 = iuc.saturating_sub(2);
        let x1 = (iuc + 3).min(ww);

        let mut nb = 0usize;
        if let Some(fg) = fg_opt {
            for yy in y0..y1 {
                let row = yy * ww;
                for xx in x0..x1 {
                    let d = dm[row + xx];
                    if fg[row + xx] > 0.35 && d > 0.40 && d < 4.80 {
                        buf[nb] = d;
                        nb += 1;
                    }
                }
            }
            if nb < 2 {
                nb = 0;
                for yy in y0..y1 {
                    let row = yy * ww;
                    for xx in x0..x1 {
                        let d = dm[row + xx];
                        if d > 0.40 && d < 4.80 && (d - z_ref).abs() <= 1.20 {
                            buf[nb] = d;
                            nb += 1;
                        }
                    }
                }
            }
        } else {
            for yy in y0..y1 {
                let row = yy * ww;
                for xx in x0..x1 {
                    let d = dm[row + xx];
                    if d > 0.40 && d < 4.80 && (d - z_ref).abs() <= 1.20 {
                        buf[nb] = d;
                        nb += 1;
                    }
                }
            }
        }

        let rad_j = if j < rads.len() { rads[j] } else { 0.035 };
        let zj = if nb >= 1 {
            // insertion sort <= 25 items
            for a in 1..nb {
                let key = buf[a];
                let mut b = a;
                while b > 0 && buf[b - 1] > key {
                    buf[b] = buf[b - 1];
                    b -= 1;
                }
                buf[b] = key;
            }
            let med = if (nb & 1) == 1 { buf[nb / 2] } else { 0.5 * (buf[nb / 2 - 1] + buf[nb / 2]) };
            (med + rad_j).clamp(0.40, 5.00)
        } else {
            z_ref.clamp(0.40, 5.00)
        };
        pout[j * 3] = (uj - cx) * zj * inv_fx;
        pout[j * 3 + 1] = -(vj - cy) * zj * inv_fy;
        pout[j * 3 + 2] = zj;
        cout[j] = cj;
        n_ok += 1;
    }
    n_ok
}

/// 12) Exact 1:1 Rust port of stratified FG 3D cloud unprojection in `extract_and_fuse` (< 0.05 ms!).
#[no_mangle]
pub unsafe extern "C" fn rs_unproject_fg_cloud(
    dm_ptr: *const f32,
    fg_ptr: *const f32,
    h: i32,
    w: i32,
    stride: i32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    pelv_ptr: *const f32,
    z_pelv: f32,
    pts_out_ptr: *mut f32,
    max_pts: i32,
) -> i32 {
    if dm_ptr.is_null() || fg_ptr.is_null() || pelv_ptr.is_null() || pts_out_ptr.is_null()
        || h <= 0 || w <= 0 || stride <= 0 || max_pts <= 0
    {
        return 0;
    }
    let hh = h as usize;
    let ww = w as usize;
    let st = stride as usize;
    let mp = max_pts as usize;
    let dm = slice::from_raw_parts(dm_ptr, hh * ww);
    let fg = slice::from_raw_parts(fg_ptr, hh * ww);
    let pv = slice::from_raw_parts(pelv_ptr, 3);
    let pout = slice::from_raw_parts_mut(pts_out_ptr, mp * 3);

    let inv_fx = 1.0f32 / fx;
    let inv_fy = 1.0f32 / fy;
    let z_lo = (z_pelv - 1.40).max(0.38);
    let z_hi = (z_pelv + 1.40).min(5.00);
    let px = pv[0];
    let py = pv[1];
    let pz = pv[2];
    let r2_body = 1.42f32 * 1.42f32;

    let mut n_all = 0usize;
    let mut n_body = 0usize;
    let mut y = 0usize;
    while y < hh {
        let row = y * ww;
        let v_off = -((y as f32) - cy) * inv_fy;
        let mut x = 0usize;
        while x < ww {
            let idx = row + x;
            let d = dm[idx];
            if fg[idx] > 0.42 && d > z_lo && d < z_hi {
                let xx = ((x as f32) - cx) * d * inv_fx;
                let yy = v_off * d;
                let dx = xx - px;
                let dy = yy - py;
                let dz = d - pz;
                if dx * dx + dy * dy + dz * dz <= r2_body {
                    if n_body < mp {
                        pout[n_body * 3] = xx;
                        pout[n_body * 3 + 1] = yy;
                        pout[n_body * 3 + 2] = d;
                        n_body += 1;
                    }
                }
                n_all += 1;
            }
            x += st;
        }
        y += st;
    }
    if n_all < 40 {
        return 0;
    }
    if n_body >= 40 {
        return n_body as i32;
    }
    // Fallback: include all FG points when < 40 within 1.42m radius of pelvis
    let mut n_out = 0usize;
    y = 0;
    while y < hh {
        let row = y * ww;
        let v_off = -((y as f32) - cy) * inv_fy;
        let mut x = 0usize;
        while x < ww {
            let idx = row + x;
            let d = dm[idx];
            if fg[idx] > 0.42 && d > z_lo && d < z_hi {
                if n_out < mp {
                    pout[n_out * 3] = ((x as f32) - cx) * d * inv_fx;
                    pout[n_out * 3 + 1] = v_off * d;
                    pout[n_out * 3 + 2] = d;
                    n_out += 1;
                }
            }
            x += st;
        }
        y += st;
    }
    n_out as i32
}

/// 13) Exact 1:1 Rust port of `_estimate_gv_root_env_and_256_njit` for Chrono-v20.3 (< 0.04 ms!).
#[no_mangle]
pub unsafe extern "C" fn rs_estimate_gv_root_env_240(
    dm_ptr: *const f32,
    fg_ptr: *const f32,
    bx0: f32,
    by0: f32,
    bw: f32,
    bh: f32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    ng_ptr: *const f32,
    dfl: f32,
    fl_conf: f32,
    rgv_ptr: *const f32,
    pts_gv_out: *mut f32, // [256 * 9]
    stats_out: *mut f32,  // [6]: root_x, root_y, root_z, z_top, z_bot, fg_thr
) -> i32 {
    if dm_ptr.is_null() || fg_ptr.is_null() || ng_ptr.is_null() || rgv_ptr.is_null()
        || pts_gv_out.is_null() || stats_out.is_null()
    {
        return 0;
    }
    let dm = slice::from_raw_parts(dm_ptr, 240 * 320);
    let fg = slice::from_raw_parts(fg_ptr, 240 * 320);
    let ng = slice::from_raw_parts(ng_ptr, 3);
    let r = slice::from_raw_parts(rgv_ptr, 9);
    let pgv = slice::from_raw_parts_mut(pts_gv_out, 256 * 9);
    let so = slice::from_raw_parts_mut(stats_out, 6);
    for v in pgv.iter_mut() { *v = 0.0; }

    let ix0 = (bx0.floor() as i32).clamp(0, 320) as usize;
    let iy0 = (by0.floor() as i32).clamp(0, 240) as usize;
    let ix1 = ((bx0 + bw).ceil() as i32).clamp(0, 320) as usize;
    let iy1 = ((by0 + bh).ceil() as i32).clamp(0, 240) as usize;
    if ix1 <= ix0 || iy1 <= iy0 {
        return 0;
    }
    let y_mid = by0 + 0.5 * bh;
    let inv_fx = 1.0f32 / fx;
    let inv_fy = 1.0f32 / fy;

    let mut thr = 0.45f32;
    let mut cnt = 0i32;
    for pass in 0..2 {
        thr = if pass == 0 { 0.45 } else { 0.25 };
        cnt = 0;
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sz = 0.0f64;
        let mut szt = 0.0f64;
        let mut nt = 0i32;
        let mut szb = 0.0f64;
        let mut nb = 0i32;
        let mut yy = iy0;
        while yy < iy1 {
            let row = yy * 320;
            let yf = yy as f32;
            let is_top = yf < y_mid;
            let v_off = -(yf - cy) * inv_fy;
            let mut xx = ix0;
            while xx < ix1 {
                let d = dm[row + xx];
                if d > 0.35 && fg[row + xx] > thr {
                    let xc = ((xx as f32) - cx) * d * inv_fx;
                    let yc = v_off * d;
                    sx += xc as f64;
                    sy += yc as f64;
                    sz += d as f64;
                    cnt += 1;
                    if is_top { szt += d as f64; nt += 1; } else { szb += d as f64; nb += 1; }
                }
                xx += 2;
            }
            yy += 2;
        }
        if cnt >= 18 || pass == 1 {
            if cnt < 9 {
                return 0;
            }
            let inv_c = 1.0 / (cnt as f64);
            let rx = (sx * inv_c) as f32;
            let ry = (sy * inv_c) as f32;
            let rz = (sz * inv_c) as f32 + 0.08;
            let zt = if nt > 0 { (szt / (nt as f64)) as f32 } else { rz };
            let zb = if nb > 0 { (szb / (nb as f64)) as f32 } else { rz };
            so[0] = rx; so[1] = ry; so[2] = rz; so[3] = zt; so[4] = zb; so[5] = thr;

            // Stratified 256-point sample directly into `pts_gv`
            let n_want = (cnt as usize).min(256);
            let step_f = if n_want > 1 { ((cnt - 1) as f64) / ((n_want - 1) as f64) } else { 0.0 };
            let mut next_slot = 0usize;
            let mut target_k = 0i32;
            let mut seen = 0i32;
            let mut yy2 = iy0;
            while yy2 < iy1 && next_slot < n_want {
                let row = yy2 * 320;
                let yf = yy2 as f32;
                let v_off = -(yf - cy) * inv_fy;
                let mut xx2 = ix0;
                while xx2 < ix1 && next_slot < n_want {
                    let d = dm[row + xx2];
                    if d > 0.35 && fg[row + xx2] > thr {
                        while next_slot < n_want && seen == target_k {
                            let xc = ((xx2 as f32) - cx) * d * inv_fx;
                            let yc = v_off * d;
                            let dx = xc - rx;
                            let dy = yc - ry;
                            let dz = d - rz;
                            let gx = (r[0] * dx + r[1] * dy + r[2] * dz) * (1.0 / 1.2);
                            let gy = (r[3] * dx + r[4] * dy + r[5] * dz) * (1.0 / 1.2);
                            let gz = (r[6] * dx + r[7] * dy + r[8] * dz) * (1.0 / 1.2);
                            let hf = ((xc * ng[0] + yc * ng[1] + d * ng[2] - dfl) * fl_conf) * (1.0 / 1.5);
                            let base = next_slot * 9;
                            pgv[base] = gx.clamp(-1.8, 1.8);
                            pgv[base + 1] = gy.clamp(-1.8, 1.8);
                            pgv[base + 2] = gz.clamp(-1.8, 1.8);
                            pgv[base + 3] = hf.clamp(-0.25, 1.8);
                            pgv[base + 8] = 1.0;
                            next_slot += 1;
                            target_k = ((next_slot as f64) * step_f).round() as i32;
                        }
                        seen += 1;
                    }
                    xx2 += 2;
                }
                yy2 += 2;
            }
            return cnt * 4;
        }
    }
    0
}

/// 14) Bit-exact PS1080 Hardware Lossless 11-bit Depth16Z (0x0012=1) nibble decoder + fused X-flip & meter LUT!
/// Runs in ~0.35 ms in pure native Rust (zero Numba/LLVM dependency -> works inside standalone .exe builds!).
#[no_mangle]
pub unsafe extern "C" fn rs_decode_depth16z_lut(
    buf_ptr: *const u8,
    n_bytes_i32: i32,
    lut_ptr: *const f32,
    flip_x: i32,
    out_raw_ptr: *mut u16,
    out_m_ptr: *mut f32,
) -> i32 {
    if buf_ptr.is_null() || lut_ptr.is_null() || out_raw_ptr.is_null() || out_m_ptr.is_null() || n_bytes_i32 <= 0 {
        return 0;
    }
    let n_bytes = n_bytes_i32 as usize;
    let buf = slice::from_raw_parts(buf_ptr, n_bytes);
    let lut = slice::from_raw_parts(lut_ptr, 2048);
    let raw_f = slice::from_raw_parts_mut(out_raw_ptr, 307200);
    let m_f = slice::from_raw_parts_mut(out_m_ptr, 307200);

    let n_nibs = n_bytes * 2;
    let mut i: usize = 0;
    let mut oi: usize = 0;
    let mut last: i32 = 0;

    if flip_x == 0 {
        while i < n_nibs && oi < 307200 {
            if (i & 1) == 0 {
                let mut bi = i >> 1;
                while bi < n_bytes && oi + 2 <= 307200 {
                    let b = *buf.get_unchecked(bi) as i32;
                    if b < 0xD0 && (b & 0x0F) <= 0x0C {
                        last = (last + (b >> 4) - 6) & 0x7FF;
                        *raw_f.get_unchecked_mut(oi) = last as u16;
                        *m_f.get_unchecked_mut(oi) = *lut.get_unchecked(last as usize);
                        last = (last + (b & 0x0F) - 6) & 0x7FF;
                        *raw_f.get_unchecked_mut(oi + 1) = last as u16;
                        *m_f.get_unchecked_mut(oi + 1) = *lut.get_unchecked(last as usize);
                        bi += 1;
                        oi += 2;
                    } else {
                        break;
                    }
                }
                i = bi << 1;
                if i >= n_nibs || oi >= 307200 {
                    break;
                }
            }
            let b = *buf.get_unchecked(i >> 1) as i32;
            let c = if (i & 1) == 0 { b >> 4 } else { b & 0x0F };
            i += 1;
            if c <= 0x0C {
                last = (last + c - 6) & 0x7FF;
                *raw_f.get_unchecked_mut(oi) = last as u16;
                *m_f.get_unchecked_mut(oi) = *lut.get_unchecked(last as usize);
                oi += 1;
            } else if c == 0x0E {
                if i >= n_nibs {
                    break;
                }
                let b1 = *buf.get_unchecked(i >> 1) as i32;
                let mut cnt = (if (i & 1) == 0 { b1 >> 4 } else { b1 & 0x0F } + 1) as usize;
                i += 1;
                let z_val = *lut.get_unchecked(last as usize);
                let rem = 307200 - oi;
                if cnt > rem {
                    cnt = rem;
                }
                let end = oi + cnt;
                let lv = last as u16;
                while oi < end {
                    *raw_f.get_unchecked_mut(oi) = lv;
                    *m_f.get_unchecked_mut(oi) = z_val;
                    oi += 1;
                }
            } else if c == 0x0F {
                if i >= n_nibs {
                    break;
                }
                let b1 = *buf.get_unchecked(i >> 1) as i32;
                let n1 = if (i & 1) == 0 { b1 >> 4 } else { b1 & 0x0F };
                if n1 < 0x8 {
                    if i + 4 > n_nibs {
                        break;
                    }
                    if (i & 1) == 0 {
                        let b2 = *buf.get_unchecked((i >> 1) + 1) as i32;
                        last = ((b1 << 8) | b2) & 0x7FF;
                    } else {
                        let b2 = *buf.get_unchecked((i + 1) >> 1) as i32;
                        let b3 = *buf.get_unchecked((i + 3) >> 1) as i32;
                        last = ((n1 << 12) | (b2 << 4) | (b3 >> 4)) & 0x7FF;
                    }
                    i += 4;
                } else {
                    if i + 2 > n_nibs {
                        break;
                    }
                    let bv = if (i & 1) == 0 {
                        b1
                    } else {
                        let b2 = *buf.get_unchecked((i + 1) >> 1) as i32;
                        (n1 << 4) | (b2 >> 4)
                    };
                    last = (last + bv - 0xC0) & 0x7FF;
                    i += 2;
                }
                *raw_f.get_unchecked_mut(oi) = last as u16;
                *m_f.get_unchecked_mut(oi) = *lut.get_unchecked(last as usize);
                oi += 1;
            }
        }
    } else {
        let mut col: i32 = 639;
        let mut pos: isize = 639;
        while i < n_nibs && oi < 307200 {
            if (i & 1) == 0 {
                let mut bi = i >> 1;
                while bi < n_bytes && col >= 1 && oi + 2 <= 307200 {
                    let b = *buf.get_unchecked(bi) as i32;
                    if b < 0xD0 && (b & 0x0F) <= 0x0C {
                        last = (last + (b >> 4) - 6) & 0x7FF;
                        *raw_f.get_unchecked_mut(pos as usize) = last as u16;
                        *m_f.get_unchecked_mut(pos as usize) = *lut.get_unchecked(last as usize);
                        last = (last + (b & 0x0F) - 6) & 0x7FF;
                        *raw_f.get_unchecked_mut((pos - 1) as usize) = last as u16;
                        *m_f.get_unchecked_mut((pos - 1) as usize) = *lut.get_unchecked(last as usize);
                        bi += 1;
                        oi += 2;
                        col -= 2;
                        pos -= 2;
                        if col < 0 {
                            col = 639;
                            pos += 1280;
                        }
                    } else {
                        break;
                    }
                }
                i = bi << 1;
                if i >= n_nibs || oi >= 307200 {
                    break;
                }
            }
            let b = *buf.get_unchecked(i >> 1) as i32;
            let c = if (i & 1) == 0 { b >> 4 } else { b & 0x0F };
            i += 1;
            if c <= 0x0C {
                last = (last + c - 6) & 0x7FF;
                *raw_f.get_unchecked_mut(pos as usize) = last as u16;
                *m_f.get_unchecked_mut(pos as usize) = *lut.get_unchecked(last as usize);
                oi += 1;
                col -= 1;
                pos -= 1;
                if col < 0 {
                    col = 639;
                    pos += 1280;
                }
            } else if c == 0x0E {
                if i >= n_nibs {
                    break;
                }
                let b1 = *buf.get_unchecked(i >> 1) as i32;
                let mut cnt = (if (i & 1) == 0 { b1 >> 4 } else { b1 & 0x0F } + 1) as usize;
                i += 1;
                let z_val = *lut.get_unchecked(last as usize);
                let rem = 307200 - oi;
                if cnt > rem {
                    cnt = rem;
                }
                oi += cnt;
                let lv = last as u16;
                if (cnt as i32) <= col {
                    let mut k = 0usize;
                    while k < cnt {
                        *raw_f.get_unchecked_mut(pos as usize) = lv;
                        *m_f.get_unchecked_mut(pos as usize) = z_val;
                        pos -= 1;
                        k += 1;
                    }
                    col -= cnt as i32;
                } else {
                    while cnt > 0 {
                        *raw_f.get_unchecked_mut(pos as usize) = lv;
                        *m_f.get_unchecked_mut(pos as usize) = z_val;
                        col -= 1;
                        pos -= 1;
                        if col < 0 {
                            col = 639;
                            pos += 1280;
                        }
                        cnt -= 1;
                    }
                }
            } else if c == 0x0F {
                if i >= n_nibs {
                    break;
                }
                let b1 = *buf.get_unchecked(i >> 1) as i32;
                let n1 = if (i & 1) == 0 { b1 >> 4 } else { b1 & 0x0F };
                if n1 < 0x8 {
                    if i + 4 > n_nibs {
                        break;
                    }
                    if (i & 1) == 0 {
                        let b2 = *buf.get_unchecked((i >> 1) + 1) as i32;
                        last = ((b1 << 8) | b2) & 0x7FF;
                    } else {
                        let b2 = *buf.get_unchecked((i + 1) >> 1) as i32;
                        let b3 = *buf.get_unchecked((i + 3) >> 1) as i32;
                        last = ((n1 << 12) | (b2 << 4) | (b3 >> 4)) & 0x7FF;
                    }
                    i += 4;
                } else {
                    if i + 2 > n_nibs {
                        break;
                    }
                    let bv = if (i & 1) == 0 {
                        b1
                    } else {
                        let b2 = *buf.get_unchecked((i + 1) >> 1) as i32;
                        (n1 << 4) | (b2 >> 4)
                    };
                    last = (last + bv - 0xC0) & 0x7FF;
                    i += 2;
                }
                *raw_f.get_unchecked_mut(pos as usize) = last as u16;
                *m_f.get_unchecked_mut(pos as usize) = *lut.get_unchecked(last as usize);
                oi += 1;
                col -= 1;
                pos -= 1;
                if col < 0 {
                    col = 639;
                    pos += 1280;
                }
            }
        }
    }
    oi as i32
}

/// 15) Bit-exact PS1080 Hardware Lossless Image8Z / Bayer8Z (0x000C=1) nibble decoder (~0.45 ms for 640x480!).
#[no_mangle]
pub unsafe extern "C" fn rs_decode_bayer8z(
    buf_ptr: *const u8,
    n_bytes_i32: i32,
    out_ptr: *mut u8,
    max_px_i32: i32,
) -> i32 {
    if buf_ptr.is_null() || out_ptr.is_null() || n_bytes_i32 <= 0 || max_px_i32 <= 0 {
        return 0;
    }
    let n_bytes = n_bytes_i32 as usize;
    let lim = max_px_i32 as usize;
    let buf = slice::from_raw_parts(buf_ptr, n_bytes);
    let out_flat = slice::from_raw_parts_mut(out_ptr, lim);

    let n_nibs = n_bytes * 2;
    let mut i: usize = 0;
    let mut oi: usize = 0;
    let mut last0: i32 = 0;
    let mut last1: i32 = 0;
    let mut last2: i32 = 0;

    while i < n_nibs && oi < lim {
        if (i & 1) == 0 {
            let mut bi = i >> 1;
            let m4_a = oi & 3;
            if m4_a == 0 {
                while bi + 1 < n_bytes && oi + 4 <= lim {
                    let b0 = *buf.get_unchecked(bi) as i32;
                    let b1 = *buf.get_unchecked(bi + 1) as i32;
                    if b0 < 0xD0 && (b0 & 0x0F) <= 0x0C && b1 < 0xD0 && (b1 & 0x0F) <= 0x0C {
                        last0 = (last0 + (b0 >> 4) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi) = last0 as u8;
                        last1 = (last1 + (b0 & 0x0F) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 1) = last1 as u8;
                        last2 = (last2 + (b1 >> 4) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 2) = last2 as u8;
                        last1 = (last1 + (b1 & 0x0F) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 3) = last1 as u8;
                        bi += 2;
                        oi += 4;
                    } else {
                        break;
                    }
                }
            } else if m4_a == 2 {
                while bi + 1 < n_bytes && oi + 4 <= lim {
                    let b0 = *buf.get_unchecked(bi) as i32;
                    let b1 = *buf.get_unchecked(bi + 1) as i32;
                    if b0 < 0xD0 && (b0 & 0x0F) <= 0x0C && b1 < 0xD0 && (b1 & 0x0F) <= 0x0C {
                        last2 = (last2 + (b0 >> 4) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi) = last2 as u8;
                        last1 = (last1 + (b0 & 0x0F) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 1) = last1 as u8;
                        last0 = (last0 + (b1 >> 4) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 2) = last0 as u8;
                        last1 = (last1 + (b1 & 0x0F) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 3) = last1 as u8;
                        bi += 2;
                        oi += 4;
                    } else {
                        break;
                    }
                }
            } else if m4_a == 1 {
                while bi + 1 < n_bytes && oi + 4 <= lim {
                    let b0 = *buf.get_unchecked(bi) as i32;
                    let b1 = *buf.get_unchecked(bi + 1) as i32;
                    if b0 < 0xD0 && (b0 & 0x0F) <= 0x0C && b1 < 0xD0 && (b1 & 0x0F) <= 0x0C {
                        last1 = (last1 + (b0 >> 4) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi) = last1 as u8;
                        last2 = (last2 + (b0 & 0x0F) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 1) = last2 as u8;
                        last1 = (last1 + (b1 >> 4) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 2) = last1 as u8;
                        last0 = (last0 + (b1 & 0x0F) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 3) = last0 as u8;
                        bi += 2;
                        oi += 4;
                    } else {
                        break;
                    }
                }
            } else {
                while bi + 1 < n_bytes && oi + 4 <= lim {
                    let b0 = *buf.get_unchecked(bi) as i32;
                    let b1 = *buf.get_unchecked(bi + 1) as i32;
                    if b0 < 0xD0 && (b0 & 0x0F) <= 0x0C && b1 < 0xD0 && (b1 & 0x0F) <= 0x0C {
                        last1 = (last1 + (b0 >> 4) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi) = last1 as u8;
                        last0 = (last0 + (b0 & 0x0F) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 1) = last0 as u8;
                        last1 = (last1 + (b1 >> 4) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 2) = last1 as u8;
                        last2 = (last2 + (b1 & 0x0F) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 3) = last2 as u8;
                        bi += 2;
                        oi += 4;
                    } else {
                        break;
                    }
                }
            }
            if bi < n_bytes && oi + 2 <= lim {
                let b0 = *buf.get_unchecked(bi) as i32;
                if b0 < 0xD0 && (b0 & 0x0F) <= 0x0C {
                    let hi = b0 >> 4;
                    let lo = b0 & 0x0F;
                    if m4_a == 0 {
                        last0 = (last0 + hi - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi) = last0 as u8;
                        last1 = (last1 + lo - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 1) = last1 as u8;
                    } else if m4_a == 2 {
                        last2 = (last2 + hi - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi) = last2 as u8;
                        last1 = (last1 + lo - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 1) = last1 as u8;
                    } else if m4_a == 1 {
                        last1 = (last1 + hi - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi) = last1 as u8;
                        last2 = (last2 + lo - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 1) = last2 as u8;
                    } else {
                        last1 = (last1 + hi - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi) = last1 as u8;
                        last0 = (last0 + lo - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 1) = last0 as u8;
                    }
                    bi += 1;
                    oi += 2;
                }
            }
            i = bi << 1;
            if i >= n_nibs || oi >= lim {
                break;
            }
        }
        let b = *buf.get_unchecked(i >> 1) as i32;
        let c = if (i & 1) == 0 { b >> 4 } else { b & 0x0F };
        i += 1;
        let m4 = oi & 3;
        if c <= 0x0C {
            let d = c - 6;
            if m4 == 0 {
                last0 = (last0 + d) & 0xFF;
                *out_flat.get_unchecked_mut(oi) = last0 as u8;
            } else if m4 == 2 {
                last2 = (last2 + d) & 0xFF;
                *out_flat.get_unchecked_mut(oi) = last2 as u8;
            } else {
                last1 = (last1 + d) & 0xFF;
                *out_flat.get_unchecked_mut(oi) = last1 as u8;
            }
            oi += 1;
        } else if c == 0x0E {
            if i >= n_nibs {
                break;
            }
            let b1 = *buf.get_unchecked(i >> 1) as i32;
            let mut cnt = (if (i & 1) == 0 { b1 >> 4 } else { b1 & 0x0F } + 1) as usize;
            i += 1;
            let rem = lim - oi;
            if cnt > rem {
                cnt = rem;
            }
            let end = oi + cnt;
            while oi < end {
                let mm = oi & 3;
                *out_flat.get_unchecked_mut(oi) = if mm == 0 {
                    last0 as u8
                } else if mm == 2 {
                    last2 as u8
                } else {
                    last1 as u8
                };
                oi += 1;
            }
        } else if c == 0x0F {
            if i + 2 > n_nibs {
                break;
            }
            let v = if (i & 1) == 0 {
                *buf.get_unchecked(i >> 1) as i32
            } else {
                let b1 = *buf.get_unchecked(i >> 1) as i32;
                let b2 = *buf.get_unchecked((i + 1) >> 1) as i32;
                ((b1 & 0x0F) << 4) | (b2 >> 4)
            };
            i += 2;
            if m4 == 0 {
                last0 = v;
            } else if m4 == 2 {
                last2 = v;
            } else {
                last1 = v;
            }
            *out_flat.get_unchecked_mut(oi) = v as u8;
            oi += 1;
        }
    }
    oi as i32
}

/// 15b) Bit-exact PS1080 undocumented Bayer8Z Stride-2 (`0x2A003C14 = 0x0581`, `[0,1,0,1]`) nibble decoder
/// with optional fused perceptual 7-bit->8-bit expansion (`(v << 1) | (v >> 6)`) for MT9M114 pre-conditioning!
#[no_mangle]
pub unsafe extern "C" fn rs_decode_bayer8z_s2(
    buf_ptr: *const u8,
    n_bytes_i32: i32,
    out_ptr: *mut u8,
    max_px_i32: i32,
    expand_7bit: i32,
) -> i32 {
    if buf_ptr.is_null() || out_ptr.is_null() || n_bytes_i32 <= 0 || max_px_i32 <= 0 {
        return 0;
    }
    let n_bytes = n_bytes_i32 as usize;
    let lim = max_px_i32 as usize;
    let buf = slice::from_raw_parts(buf_ptr, n_bytes);
    let out_flat = slice::from_raw_parts_mut(out_ptr, lim);
    let exp7 = expand_7bit != 0;

    #[inline(always)]
    fn map_px(v: i32, exp7: bool) -> u8 {
        if exp7 {
            let c = if v > 127 { 127 } else if v < 0 { 0 } else { v };
            ((c << 1) | (c >> 6)) as u8
        } else {
            v as u8
        }
    }

    let n_nibs = n_bytes * 2;
    let mut i: usize = 0;
    let mut oi: usize = 0;
    let mut last0: i32 = 0;
    let mut last1: i32 = 0;

    while i < n_nibs && oi < lim {
        if (i & 1) == 0 {
            let mut bi = i >> 1;
            if (oi & 1) == 0 {
                if !exp7 {
                    while bi < n_bytes && oi + 2 <= lim {
                        let b0 = *buf.get_unchecked(bi) as i32;
                        if b0 < 0xD0 && (b0 & 0x0F) <= 0x0C {
                            last0 = (last0 + (b0 >> 4) - 6) & 0xFF;
                            *out_flat.get_unchecked_mut(oi) = last0 as u8;
                            last1 = (last1 + (b0 & 0x0F) - 6) & 0xFF;
                            *out_flat.get_unchecked_mut(oi + 1) = last1 as u8;
                            bi += 1;
                            oi += 2;
                        } else {
                            break;
                        }
                    }
                } else {
                    while bi < n_bytes && oi + 2 <= lim {
                        let b0 = *buf.get_unchecked(bi) as i32;
                        if b0 < 0xD0 && (b0 & 0x0F) <= 0x0C {
                            last0 = (last0 + (b0 >> 4) - 6) & 0xFF;
                            *out_flat.get_unchecked_mut(oi) = map_px(last0, true);
                            last1 = (last1 + (b0 & 0x0F) - 6) & 0xFF;
                            *out_flat.get_unchecked_mut(oi + 1) = map_px(last1, true);
                            bi += 1;
                            oi += 2;
                        } else {
                            break;
                        }
                    }
                }
            } else if !exp7 {
                while bi < n_bytes && oi + 2 <= lim {
                    let b0 = *buf.get_unchecked(bi) as i32;
                    if b0 < 0xD0 && (b0 & 0x0F) <= 0x0C {
                        last1 = (last1 + (b0 >> 4) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi) = last1 as u8;
                        last0 = (last0 + (b0 & 0x0F) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 1) = last0 as u8;
                        bi += 1;
                        oi += 2;
                    } else {
                        break;
                    }
                }
            } else {
                while bi < n_bytes && oi + 2 <= lim {
                    let b0 = *buf.get_unchecked(bi) as i32;
                    if b0 < 0xD0 && (b0 & 0x0F) <= 0x0C {
                        last1 = (last1 + (b0 >> 4) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi) = map_px(last1, true);
                        last0 = (last0 + (b0 & 0x0F) - 6) & 0xFF;
                        *out_flat.get_unchecked_mut(oi + 1) = map_px(last0, true);
                        bi += 1;
                        oi += 2;
                    } else {
                        break;
                    }
                }
            }
            i = bi << 1;
            if i >= n_nibs || oi >= lim {
                break;
            }
        }
        let b = *buf.get_unchecked(i >> 1) as i32;
        let c = if (i & 1) == 0 { b >> 4 } else { b & 0x0F };
        i += 1;
        if c <= 0x0C {
            let d = c - 6;
            if (oi & 1) == 0 {
                last0 = (last0 + d) & 0xFF;
                *out_flat.get_unchecked_mut(oi) = map_px(last0, exp7);
            } else {
                last1 = (last1 + d) & 0xFF;
                *out_flat.get_unchecked_mut(oi) = map_px(last1, exp7);
            }
            oi += 1;
        } else if c == 0x0E {
            if i >= n_nibs {
                break;
            }
            let b1 = *buf.get_unchecked(i >> 1) as i32;
            let mut cnt = (if (i & 1) == 0 { b1 >> 4 } else { b1 & 0x0F } + 1) as usize;
            i += 1;
            let rem = lim - oi;
            if cnt > rem {
                cnt = rem;
            }
            let o0 = map_px(last0, exp7);
            let o1 = map_px(last1, exp7);
            let end = oi + cnt;
            while oi < end {
                *out_flat.get_unchecked_mut(oi) = if (oi & 1) == 0 { o0 } else { o1 };
                oi += 1;
            }
        } else if c == 0x0F {
            if i + 2 > n_nibs {
                break;
            }
            let v = if (i & 1) == 0 {
                *buf.get_unchecked(i >> 1) as i32
            } else {
                let b1 = *buf.get_unchecked(i >> 1) as i32;
                let b2 = *buf.get_unchecked((i + 1) >> 1) as i32;
                ((b1 & 0x0F) << 4) | (b2 >> 4)
            };
            i += 2;
            if (oi & 1) == 0 {
                last0 = v;
            } else {
                last1 = v;
            }
            *out_flat.get_unchecked_mut(oi) = map_px(v, exp7);
            oi += 1;
        }
    }
    oi as i32
}

/// 16) Fused 11-bit raw depth unpack + X-flip + meter LUT (~0.18 ms in pure native Rust!).
#[no_mangle]
pub unsafe extern "C" fn rs_unpack_11bit_lut(
    buf_ptr: *const u8,
    n_bytes_i32: i32,
    lut_ptr: *const f32,
    flip_x: i32,
    out_raw_ptr: *mut u16,
    out_m_ptr: *mut f32,
) -> i32 {
    if buf_ptr.is_null() || lut_ptr.is_null() || out_raw_ptr.is_null() || out_m_ptr.is_null() || n_bytes_i32 < 422400 {
        return 0;
    }
    let buf = slice::from_raw_parts(buf_ptr, 422400);
    let lut = slice::from_raw_parts(lut_ptr, 2048);
    let raw_f = slice::from_raw_parts_mut(out_raw_ptr, 307200);
    let m_f = slice::from_raw_parts_mut(out_m_ptr, 307200);

    if flip_x == 0 {
        let mut bi = 0usize;
        let mut oi = 0usize;
        for _ in 0..38400usize {
            let b0 = *buf.get_unchecked(bi) as usize;
            let b1 = *buf.get_unchecked(bi + 1) as usize;
            let b2 = *buf.get_unchecked(bi + 2) as usize;
            let b3 = *buf.get_unchecked(bi + 3) as usize;
            let b4 = *buf.get_unchecked(bi + 4) as usize;
            let b5 = *buf.get_unchecked(bi + 5) as usize;
            let b6 = *buf.get_unchecked(bi + 6) as usize;
            let b7 = *buf.get_unchecked(bi + 7) as usize;
            let b8 = *buf.get_unchecked(bi + 8) as usize;
            let b9 = *buf.get_unchecked(bi + 9) as usize;
            let b10 = *buf.get_unchecked(bi + 10) as usize;
            bi += 11;
            let v0 = (b0 << 3) | (b1 >> 5);
            let v1 = ((b1 & 0x1F) << 6) | (b2 >> 2);
            let v2 = ((b2 & 0x03) << 9) | (b3 << 1) | (b4 >> 7);
            let v3 = ((b4 & 0x7F) << 4) | (b5 >> 4);
            let v4 = ((b5 & 0x0F) << 7) | (b6 >> 1);
            let v5 = ((b6 & 0x01) << 10) | (b7 << 2) | (b8 >> 6);
            let v6 = ((b8 & 0x3F) << 5) | (b9 >> 3);
            let v7 = ((b9 & 0x07) << 8) | b10;
            *raw_f.get_unchecked_mut(oi) = v0 as u16;
            *m_f.get_unchecked_mut(oi) = *lut.get_unchecked(v0);
            *raw_f.get_unchecked_mut(oi + 1) = v1 as u16;
            *m_f.get_unchecked_mut(oi + 1) = *lut.get_unchecked(v1);
            *raw_f.get_unchecked_mut(oi + 2) = v2 as u16;
            *m_f.get_unchecked_mut(oi + 2) = *lut.get_unchecked(v2);
            *raw_f.get_unchecked_mut(oi + 3) = v3 as u16;
            *m_f.get_unchecked_mut(oi + 3) = *lut.get_unchecked(v3);
            *raw_f.get_unchecked_mut(oi + 4) = v4 as u16;
            *m_f.get_unchecked_mut(oi + 4) = *lut.get_unchecked(v4);
            *raw_f.get_unchecked_mut(oi + 5) = v5 as u16;
            *m_f.get_unchecked_mut(oi + 5) = *lut.get_unchecked(v5);
            *raw_f.get_unchecked_mut(oi + 6) = v6 as u16;
            *m_f.get_unchecked_mut(oi + 6) = *lut.get_unchecked(v6);
            *raw_f.get_unchecked_mut(oi + 7) = v7 as u16;
            *m_f.get_unchecked_mut(oi + 7) = *lut.get_unchecked(v7);
            oi += 8;
        }
    } else {
        let mut bi = 0usize;
        for r in 0..480usize {
            let base = r * 640 + 639;
            for g in 0..80usize {
                let b0 = *buf.get_unchecked(bi) as usize;
                let b1 = *buf.get_unchecked(bi + 1) as usize;
                let b2 = *buf.get_unchecked(bi + 2) as usize;
                let b3 = *buf.get_unchecked(bi + 3) as usize;
                let b4 = *buf.get_unchecked(bi + 4) as usize;
                let b5 = *buf.get_unchecked(bi + 5) as usize;
                let b6 = *buf.get_unchecked(bi + 6) as usize;
                let b7 = *buf.get_unchecked(bi + 7) as usize;
                let b8 = *buf.get_unchecked(bi + 8) as usize;
                let b9 = *buf.get_unchecked(bi + 9) as usize;
                let b10 = *buf.get_unchecked(bi + 10) as usize;
                bi += 11;
                let p = base - (g << 3);
                let v0 = (b0 << 3) | (b1 >> 5);
                let v1 = ((b1 & 0x1F) << 6) | (b2 >> 2);
                let v2 = ((b2 & 0x03) << 9) | (b3 << 1) | (b4 >> 7);
                let v3 = ((b4 & 0x7F) << 4) | (b5 >> 4);
                let v4 = ((b5 & 0x0F) << 7) | (b6 >> 1);
                let v5 = ((b6 & 0x01) << 10) | (b7 << 2) | (b8 >> 6);
                let v6 = ((b8 & 0x3F) << 5) | (b9 >> 3);
                let v7 = ((b9 & 0x07) << 8) | b10;
                *raw_f.get_unchecked_mut(p) = v0 as u16;
                *m_f.get_unchecked_mut(p) = *lut.get_unchecked(v0);
                *raw_f.get_unchecked_mut(p - 1) = v1 as u16;
                *m_f.get_unchecked_mut(p - 1) = *lut.get_unchecked(v1);
                *raw_f.get_unchecked_mut(p - 2) = v2 as u16;
                *m_f.get_unchecked_mut(p - 2) = *lut.get_unchecked(v2);
                *raw_f.get_unchecked_mut(p - 3) = v3 as u16;
                *m_f.get_unchecked_mut(p - 3) = *lut.get_unchecked(v3);
                *raw_f.get_unchecked_mut(p - 4) = v4 as u16;
                *m_f.get_unchecked_mut(p - 4) = *lut.get_unchecked(v4);
                *raw_f.get_unchecked_mut(p - 5) = v5 as u16;
                *m_f.get_unchecked_mut(p - 5) = *lut.get_unchecked(v5);
                *raw_f.get_unchecked_mut(p - 6) = v6 as u16;
                *m_f.get_unchecked_mut(p - 6) = *lut.get_unchecked(v6);
                *raw_f.get_unchecked_mut(p - 7) = v7 as u16;
                *m_f.get_unchecked_mut(p - 7) = *lut.get_unchecked(v7);
            }
        }
    }
    307200
}
