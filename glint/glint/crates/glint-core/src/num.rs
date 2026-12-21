//! Exact half-precision / bfloat16 conversions and the rounding helpers the
//! Muse Glimmer QAT recipe specifies (fp16 scales, RTNE everywhere).

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> f16 with round-to-nearest-even (IEEE).
#[inline(always)]
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut r = m >> shift;
        if rem > half || (rem == half && (r & 1) == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) {
        r += 1; // may carry into exponent: correct behaviour
    }
    sign | r as u16
}

/// Round a float through fp16 (the spec's `fp16(...)`).
#[inline(always)]
pub fn fp16_round(f: f32) -> f32 {
    f16_to_f32(f32_to_f16(f))
}

#[inline(always)]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline(always)]
pub fn f32_to_bf16(f: f32) -> u16 {
    let x = f.to_bits();
    if f.is_nan() {
        return ((x >> 16) | 0x40) as u16;
    }
    let lsb = (x >> 16) & 1;
    ((x.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

/// 64K-entry lookup table, f16 bits -> f32. 256 KiB, built once.
pub struct F16Table(Box<[f32]>);
impl F16Table {
    pub fn new() -> Self {
        let mut v = vec![0f32; 65536];
        for (i, o) in v.iter_mut().enumerate() {
            *o = f16_to_f32(i as u16);
        }
        F16Table(v.into_boxed_slice())
    }
    #[inline(always)]
    pub fn get(&self, h: u16) -> f32 {
        unsafe { *self.0.get_unchecked(h as usize) }
    }
}

pub fn f16_table() -> &'static F16Table {
    use std::sync::OnceLock;
    static T: OnceLock<F16Table> = OnceLock::new();
    T.get_or_init(F16Table::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f16_roundtrip_all() {
        for h in 0u16..=0xffff {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "h={h:#x}");
        }
    }
    #[test]
    fn f16_rtne() {
        // 1 + 2^-11 is exactly halfway between 1 and next f16 -> even (1.0)
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
        assert_eq!(fp16_round(2f32.powi(-24)), 2f32.powi(-24));
    }
}
