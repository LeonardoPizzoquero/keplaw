//! Functions around the whole formula. The search undoes each on the target and looks for what is inside.

use crate::expr::{Expr, Function};

pub struct Transform {
    /// The formula, given what is inside.
    pub wrap: fn(Expr) -> Expr,
    /// The target, given the value inside.
    pub apply: fn(f64) -> f64,
    /// The value inside, given the target. Not finite where there is none.
    undo: fn(f64) -> f64,
    pub cost: f32,
    /// Makes sense under a power that multiplies everything.
    scalable: bool,
    /// A product inside is not simply a product outside, so the logarithms are worth a search of their own.
    pub new_in_logs: bool,
    /// Common enough to also try `1 + product` and `1 - product` inside.
    pub common: bool,
    /// Common enough to try with many products of powers in front.
    pub with_many_powers: bool,
}

const PLAIN: Transform = Transform {
    wrap: |inside| inside,
    apply: |z| z,
    undo: |y| y,
    cost: 0.0,
    scalable: true,
    new_in_logs: true,
    common: true,
    with_many_powers: true,
};

static TRANSFORMS: [Transform; 9] = [
    PLAIN,
    Transform {
        wrap: |inside| inside.fixed_power(0.5),
        apply: f64::sqrt,
        undo: |y| if y >= 0.0 { y * y } else { f64::NAN },
        cost: 0.8,
        ..PLAIN
    },
    Transform {
        wrap: |inside| inside.fixed_power(-1.0),
        apply: f64::recip,
        undo: f64::recip,
        cost: 0.8,
        new_in_logs: false,
        common: false,
        ..PLAIN
    },
    Transform {
        wrap: |inside| inside.fixed_power(0.5).fixed_power(-1.0),
        apply: |z| 1.0 / z.sqrt(),
        undo: |y| if y > 0.0 { 1.0 / y / y } else { f64::NAN },
        cost: 1.2,
        new_in_logs: false,
        common: false,
        ..PLAIN
    },
    Transform {
        wrap: |inside| inside.fixed_power(2.0),
        apply: |z| z * z,
        undo: f64::sqrt,
        cost: 0.8,
        new_in_logs: false,
        common: false,
        with_many_powers: false,
        ..PLAIN
    },
    Transform {
        wrap: |inside| Expr::call(Function::Exp, inside),
        apply: f64::exp,
        undo: f64::ln,
        cost: 1.0,
        common: false,
        with_many_powers: false,
        ..PLAIN
    },
    Transform {
        wrap: |inside| Expr::call(Function::Log, inside),
        apply: f64::ln,
        undo: f64::exp,
        cost: 1.0,
        scalable: false,
        common: false,
        with_many_powers: false,
        ..PLAIN
    },
    Transform {
        wrap: |inside| Expr::call(Function::Asin, inside),
        apply: f64::asin,
        undo: f64::sin,
        cost: 1.0,
        scalable: false,
        common: false,
        with_many_powers: false,
        ..PLAIN
    },
    Transform {
        wrap: |inside| Expr::call(Function::Acos, inside),
        apply: f64::acos,
        undo: f64::cos,
        cost: 1.0,
        scalable: false,
        common: false,
        with_many_powers: false,
        ..PLAIN
    },
];

/// The transforms that can be undone on every value of the target, with the values inside.
pub fn undo_all(target: &[f64], has_powers: bool) -> Vec<(&'static Transform, Vec<f64>)> {
    let undo = |transform: &'static Transform| {
        let inside: Vec<f64> = target.iter().map(|y| (transform.undo)(*y)).collect();
        let returns = |(z, y): (&f64, &f64)| {
            let back = (transform.apply)(*z);
            z.is_finite() && back.is_finite() && (back - y).abs() <= 1e-6 * y.abs().max(1e-9)
        };
        inside.iter().zip(target).all(returns).then_some((transform, inside))
    };
    TRANSFORMS.iter().filter(|transform| transform.scalable || !has_powers).filter_map(undo).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undoes_what_it_applies() {
        let target = [0.2, 0.5, 0.9];
        let all = undo_all(&target, false);
        assert_eq!(all.len(), 9);
        for (transform, inside) in all {
            let columns = [inside];
            let values = (transform.wrap)(Expr::Variable(0)).evaluate(&columns, 3);
            for (value, y) in values.iter().zip(target) {
                assert!((value - y).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn leaves_out_what_the_target_does_not_allow() {
        assert_eq!(undo_all(&[-2.0, 3.0], true).len(), 2); // itself and its inverse
    }
}
