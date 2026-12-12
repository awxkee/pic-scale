/*
 * // Copyright (c) Radzivon Bartoshyk 11/2025. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
use std::ops::Div;

#[inline(always)]
fn mulhi_i64(x: i64, y: i64) -> i64 {
    let xl = x as i128;
    let yl = y as i128;
    ((xl * yl) >> 64) as i64
}

/// Division by a divisor fixed in advance, as a multiplication and a shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DividerI64 {
    magic: i64,
    more: u8,
    divisor: i64,
}

impl DividerI64 {
    pub(crate) fn new(divisor: i64) -> DividerI64 {
        let ud: u64 = divisor as u64;
        let ud: u64 = if divisor < 0 {
            divisor.wrapping_neg() as u64
        } else {
            ud
        };
        let floor_log_2_d = 63 - ud.leading_zeros();
        if (ud & (ud - 1)) == 0 {
            // Branchfree and non-branchfree cases are the same
            return DividerI64 {
                magic: 0,
                more: floor_log_2_d as u8,
                divisor,
            };
        }
        // the dividend here is 2**(floor_log_2_d + 63), so the low 64 bit word
        // is 0 and the high word is floor_log_2_d - 1
        let num = 1u64 << (floor_log_2_d - 1);
        let u_div = ud as u128;
        let dividend = (num as u128) << 64;
        let v = (dividend / u_div, dividend % u_div);
        let (mut proposed_m, rem) = (v.0 as u64, v.1 as u64);
        let e = ud - rem;

        // We are going to start with a power of floor_log_2_d - 1.
        // This works if e < 2**floor_log_2_d.
        let mut more: u8 = if e < (1u64 << floor_log_2_d) {
            // This power works
            (floor_log_2_d - 1) as u8
        } else {
            // We need to go one higher. This should not make proposed_m
            // overflow, but it will make it negative when interpreted as an
            // int32_t.
            proposed_m += proposed_m;
            let twice_rem = rem + rem;
            if twice_rem >= ud || twice_rem < rem {
                proposed_m += 1;
            }
            (floor_log_2_d | 0x40) as u8
        };
        proposed_m += 1;
        let mut magic: i64 = proposed_m as i64;

        // Mark if we are negative
        if divisor < 0 {
            more |= 0x80;
            magic = -magic;
        }
        DividerI64 {
            magic,
            more,
            divisor,
        }
    }
}

impl Div<DividerI64> for i64 {
    type Output = i64;

    #[inline(always)]
    fn div(self, denom: DividerI64) -> Self::Output {
        let shift = denom.more & 0x3F;

        if denom.magic == 0 {
            // shift path
            let mask = (1u64 << shift) - 1;
            let uq: u64 = (self as u64).wrapping_add((self >> 63) as u64 & mask);
            let mut q = uq as i64;
            q >>= shift;
            // must be arithmetic shift and then sign-extend
            let sign: i64 = (denom.more >> 7) as i64;
            q = (q ^ sign) - sign;
            q
        } else {
            let mut uq = mulhi_i64(self, denom.magic);
            if (denom.more & 0x40) != 0 {
                // must be arithmetic shift and then sign extend
                let sign: i64 = (denom.more >> 7) as i64;
                // q += (more < 0 ? -numer : numer)
                uq = uq.wrapping_add(((self as u64) ^ sign as u64) as i64 - sign);
            }
            let mut q = uq;
            q >>= shift;
            q += (q < 0) as i64;
            q
        }
    }
}

impl DividerI64 {
    /// The quotient rounded towards negative infinity; the divisor must be positive.
    #[inline(always)]
    pub(crate) fn div_floor(self, numerator: i64) -> i64 {
        debug_assert!(self.divisor > 0);
        let quotient = numerator / self;
        quotient - ((numerator - quotient * self.divisor) < 0) as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_division_matches_div_euclid() {
        let divisors = [
            1,
            2,
            3,
            6,
            7,
            10,
            15,
            150,
            640,
            1706,
            3840,
            7680,
            65536,
            (1 << 23) - 2,
            1 << 40,
            i64::MAX,
        ];
        let mut values = vec![
            i64::MIN + 1,
            i64::MAX,
            -(1 << 53),
            1 << 53,
            -(1 << 40) - 1,
            (1 << 40) + 1,
        ];
        values.extend(-5000..=5000);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20_000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            values.push((state as i64) >> (state >> 58));
        }
        for divisor in divisors {
            let divider = DividerI64::new(divisor);
            for &value in &values {
                assert_eq!(
                    divider.div_floor(value),
                    value.div_euclid(divisor),
                    "{value} / {divisor}"
                );
                assert_eq!(value / divider, value / divisor, "{value} / {divisor}");
            }
        }
    }
}
