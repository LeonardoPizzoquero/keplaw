//! The blocks that the direct search combines: thousands of short expressions of the inputs.

use rayon::prelude::*;
use std::f64::consts::PI;

use super::block::{Block, Node, SAMPLE, Unary, distinct, monomials};

/// How much to try. The deep pass is several times larger, and only runs when the quick one came close.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Depth {
    Quick,
    Deep,
}

impl Depth {
    pub fn pick(self, quick: usize, deep: usize) -> usize {
        match self {
            Self::Quick => quick,
            Self::Deep => deep,
        }
    }
}

/// Exponents of the products of powers, with their costs.
const EXPONENTS: [(f64, f32); 8] =
    [(1.0, 1.0), (-1.0, 1.0), (2.0, 2.0), (-2.0, 2.0), (0.5, 2.5), (-0.5, 2.5), (3.0, 3.1), (-3.0, 3.1)];
/// Numbers that laws often have inside a function.
const COMMON: [f64; 6] = [1.0, 0.5, 2.0, 0.5 / PI, PI, 2.0 * PI];
/// Parts of the typical size of an input, for numbers that are not common.
const PARTS: [f64; 3] = [0.3, 1.0, 3.0];

pub struct Library {
    pub monomials: Vec<Block>,
    /// Blocks to add up.
    pub terms: Vec<Block>,
    /// Blocks to multiply; the powers of the inputs are left out, because every fit has them.
    pub factors: Vec<Block>,
}

fn first(blocks: &[Block], count: usize) -> &[Block] {
    &blocks[..count.min(blocks.len())]
}

/// Every pair of different blocks.
fn couples(blocks: &[Block]) -> impl Iterator<Item = (&Block, &Block)> {
    blocks.iter().enumerate().flat_map(|(i, a)| blocks[i + 1..].iter().map(move |b| (a, b)))
}

/// `join` of every block of `left` with every block of `right`.
fn cross(left: &[Block], right: &[Block], join: impl Fn(&Block, &Block) -> Block + Sync) -> Vec<Block> {
    left.par_iter().flat_map_iter(|a| right.iter().map(|b| join(a, b))).collect()
}

/// `a + scale * b` for every pair and both scales.
fn combine(left: &[Block], scales: [f64; 2], right: &[Block], cost: f32) -> Vec<Block> {
    let both = move |a: &Block, b: &Block| scales.map(|scale| a.add(scale, b, cost));
    left.par_iter().flat_map_iter(|a| right.iter().flat_map(move |b| both(a, b))).collect()
}

struct Builder {
    depth: Depth,
    variables: Vec<Block>,
    /// Products of powers with all exponents, and with exponents 1 and -1 only.
    all_powers: Vec<Block>,
    simple_powers: Vec<Block>,
    monomials: Vec<Block>,
    /// `x - y` and `x + y`, in this order for every pair.
    differences: Vec<Block>,
    /// `x²` and `(x - y)²`
    squares: Vec<Block>,
    square_pairs: Vec<Block>,
}

impl Library {
    pub fn new(rows: &[Vec<f64>], columns: &[usize], depth: Depth) -> Self {
        Builder::new(rows, columns, depth).build()
    }
}

impl Builder {
    fn new(rows: &[Vec<f64>], columns: &[usize], depth: Depth) -> Self {
        let all_powers = distinct(monomials(rows, columns, &EXPONENTS, depth.pick(2000, 6000)), 12_000);
        let simple_powers = distinct(monomials(rows, columns, &EXPONENTS[..2], depth.pick(900, 1500)), 2500);
        let mixed = [first(&all_powers, depth.pick(400, 2000)), first(&simple_powers, depth.pick(300, 1200))].concat();
        let variable = |&column: &usize| {
            let values = rows[..SAMPLE].iter().map(|row| row[column]).collect();
            Block::new(Node::Monomial(vec![(column, 1.0)]), 1.0, values)
        };
        let variables: Vec<Block> = columns.iter().map(variable).collect();
        let differences: Vec<Block> =
            couples(&variables).flat_map(|(a, b)| [a.add(-1.0, b, 0.3), a.add(1.0, b, 0.3)]).collect();
        let mut squares: Vec<Block> = variables.iter().map(|a| a.apply(Unary::Square, 1.0, 0.5)).collect();
        squares.extend(differences.iter().step_by(2).map(|a| a.apply(Unary::Square, 1.0, 0.0)));
        let square_pairs = couples(&squares).map(|(a, b)| a.add(1.0, b, 0.0)).collect();
        Self {
            depth,
            variables,
            all_powers,
            simple_powers,
            monomials: distinct(mixed, 6000),
            differences,
            squares,
            square_pairs: distinct(square_pairs, depth.pick(300, 1000)),
        }
    }

    fn build(self) -> Library {
        let sums = self.sums();
        let functions = self.functions();
        let products = self.products_with_functions();
        let long_products = self.long_products();
        let terms = self.terms(&sums, &functions, &products, &long_products);
        let factors = self.factors(&sums, &functions, &products, &long_products, &terms);
        Library { monomials: self.monomials, terms, factors }
    }

    /// Sums of two products of powers, or of one and a number.
    fn sums(&self) -> Vec<Block> {
        let short = first(&self.monomials, self.depth.pick(30, 80));
        let mut sums: Vec<Block> =
            couples(short).flat_map(|(a, b)| [a.add(-1.0, b, 0.5), a.add(1.0, b, 0.5)]).collect();
        let shifted = |a: &Block| {
            [-1.0, 1.0, 2.0, -2.0, 0.5, -0.5]
                .map(|scale: f64| a.affine(1.0, scale, if scale.abs() == 1.0 { 0.6 } else { 1.3 }))
        };
        sums.par_extend(self.monomials.par_iter().flat_map_iter(shifted));
        sums.extend(self.differences.iter().cloned());
        for a in first(&self.monomials, 40) {
            let size = a.typical_size();
            sums.extend(PARTS.iter().flat_map(|part| [1.0, -1.0].map(|scale| a.affine(part * size, scale, 0.9))));
        }
        distinct(sums, self.depth.pick(4000, 10_000))
    }

    /// Functions of products of powers and of differences.
    fn functions(&self) -> Vec<Block> {
        let scales = first_scales(self.depth);
        let arguments = [first(&self.monomials, self.depth.pick(150, 500)), &self.differences].concat();
        let common = |a: &Block| -> Vec<Block> {
            let at = |&scale: &f64| {
                [
                    a.apply(Unary::Sin, scale, 1.0),
                    a.apply(Unary::Cos, scale, 1.0),
                    a.apply(Unary::Exp, scale, 1.0),
                    a.apply(Unary::Exp, -scale, 1.1),
                    a.apply(Unary::Tanh, scale, 1.0),
                ]
            };
            scales.iter().flat_map(at).collect()
        };
        let mut functions: Vec<Block> = arguments.par_iter().flat_map_iter(common).collect();
        functions.par_extend(arguments.par_iter().map(|a| a.apply(Unary::Log, 1.0, 1.0)));
        let moving =
            cross(&self.differences, first(&self.simple_powers, self.depth.pick(40, 120)), |a, b| a.multiply(b, 0.2));
        let waves = |a: &Block| -> Vec<Block> {
            scales[..3].iter().flat_map(|&s| [a.apply(Unary::Sin, s, 1.0), a.apply(Unary::Cos, s, 1.0)]).collect()
        };
        functions.par_extend(moving.par_iter().flat_map_iter(waves));
        let fitted = |a: &Block| -> Vec<Block> {
            let size = a.typical_size();
            let at = |part: &f64| {
                [
                    a.apply(Unary::Exp, part / size, 1.2),
                    a.apply(Unary::Exp, -part / size, 1.2),
                    a.apply(Unary::Tanh, part / size, 1.2),
                    a.apply(Unary::Sin, part / size, 1.3),
                    a.apply(Unary::Cos, part / size, 1.3),
                ]
            };
            PARTS.iter().flat_map(at).collect()
        };
        functions.par_extend(first(&arguments, 60).par_iter().flat_map_iter(fitted));
        distinct(functions, self.depth.pick(4000, 9000))
    }

    /// A product of powers times a function of an input or of a difference.
    fn products_with_functions(&self) -> Vec<Block> {
        let simple = |a: &Block| {
            [
                a.apply(Unary::Sin, 1.0, 0.8),
                a.apply(Unary::Cos, 1.0, 0.8),
                a.apply(Unary::Exp, -1.0, 0.9),
                a.apply(Unary::Exp, 1.0, 0.9),
            ]
        };
        let functions = distinct(self.variables.iter().chain(&self.differences).flat_map(simple).collect(), 200);
        let powers = first(&self.monomials, self.depth.pick(120, 400));
        distinct(cross(&functions, powers, |f, m| m.multiply(f, 0.2)), self.depth.pick(4000, 12_000))
    }

    /// Two inputs times the sine or cosine of an angle, roots times one, and squares times powers.
    fn long_products(&self) -> [Vec<Block>; 2] {
        let angles: Vec<Block> = (self.variables.iter().chain(self.differences.iter().step_by(2)))
            .flat_map(|a| [a.apply(Unary::Sin, 1.0, 0.3), a.apply(Unary::Cos, 1.0, 0.3)])
            .collect();
        let mut projected = vec![];
        for angle in &angles {
            for (i, a) in self.variables.iter().enumerate() {
                projected.extend(self.variables[i..].iter().map(|b| a.multiply(b, 0.0).multiply(angle, 0.0)));
            }
        }
        for angle in &angles {
            let roots = first(&self.simple_powers, 60).iter().map(|m| m.apply(Unary::Sqrt, 1.0, 0.5));
            projected.extend(roots.map(|root| root.multiply(angle, 0.0)));
        }
        let quadratic = [&self.squares[..], &self.differences].concat();
        let scaled = cross(&quadratic, first(&self.monomials, 60), |a, m| a.multiply(m, 0.2));
        [distinct(projected, 3000), distinct(scaled, 3000)]
    }

    fn terms(&self, sums: &[Block], functions: &[Block], products: &[Block], long: &[Vec<Block>; 2]) -> Vec<Block> {
        let powers_of_sum = |a: &Block| {
            [
                a.apply(Unary::Square, 1.0, 0.6),
                a.apply(Unary::Inverse, 1.0, 0.6),
                a.apply(Unary::Sqrt, 1.0, 0.8),
                a.apply(Unary::InverseSqrt, 1.0, 1.0),
                a.apply(Unary::InverseSquare, 1.0, 1.0),
            ]
        };
        let mut powers: Vec<Block> =
            first(sums, self.depth.pick(800, 2500)).par_iter().flat_map_iter(powers_of_sum).collect();
        powers.extend(first(functions, 600).iter().map(|a| a.apply(Unary::Square, 1.0, 0.6)));
        let powers = distinct(powers, self.depth.pick(3000, 8000));
        let most = self.depth.pick(3000, 6000);
        let mut terms = [
            first(&self.monomials, most / 3),
            first(functions, most / 5),
            first(&powers, most / 5),
            first(sums, most / 10),
            first(products, most / 3),
            first(&self.square_pairs, most / 8),
            first(&long[0], most / 8),
            first(&long[1], most / 10),
        ]
        .concat();
        terms.extend(cross(first(&self.monomials, 40), first(&powers, 150), |a, b| a.multiply(b, 0.3)));
        distinct(terms, most * 3 / 2)
    }

    fn factors(
        &self,
        sums: &[Block],
        functions: &[Block],
        products: &[Block],
        [projected, _]: &[Vec<Block>; 2],
        terms: &[Block],
    ) -> Vec<Block> {
        let mut factors = [sums, functions].concat();
        factors.par_extend(self.all_powers.par_iter().map(|a| a.apply(Unary::Exp, 1.0, 0.8)));
        // `exp(x) - 1` is how radiation laws look; its scale matters, so all common ones are tried.
        let exponentials = |a: &Block| -> Vec<Block> {
            let at = |&s: &f64| [a.apply(Unary::ExpMinusOne, s, 1.2), a.apply(Unary::ExpPlusOne, s, 1.5)];
            COMMON.iter().flat_map(at).collect()
        };
        let curves = |a: &Block| -> Vec<Block> {
            let at = |&s: &f64| {
                [
                    a.apply(Unary::ExpMinusOne, s, 1.2),
                    a.apply(Unary::ExpPlusOne, s, 1.5),
                    a.apply(Unary::Sin, s, 1.0),
                    a.apply(Unary::Cos, s, 1.0),
                    a.apply(Unary::Tanh, s, 1.2),
                ]
            };
            COMMON.iter().flat_map(at).collect()
        };
        factors.par_extend(self.simple_powers.par_iter().flat_map_iter(curves));
        factors.extend(self.simple_powers.iter().map(|a| a.apply(Unary::Log, 1.0, 1.0)));
        let around_one = |a: &Block| [a.affine(1.0, -1.0, 0.6), a.affine(1.0, 1.0, 0.6)];
        factors.par_extend(products.par_iter().chain(first(functions, 3000)).flat_map_iter(around_one));
        factors.extend(self.square_pairs.iter().cloned());
        factors.extend(self.square_triples());
        factors.extend(projected.iter().cloned());
        // With a factor of two, as in the law of cosines.
        factors.extend(combine(first(&self.square_pairs, 200), [-2.0, 2.0], first(projected, 300), 0.5));
        let mut scales = self.simple_powers.clone();
        scales.extend_from_slice(first(&self.all_powers, 300));
        let bell = |a: &Block, b: &Block| a.multiply(b, 0.2).apply(Unary::Exp, 1.0, 0.8);
        factors.extend(cross(&self.squares, first(&scales, 600), bell));
        factors.extend(combine(first(&self.square_pairs, 150), [-2.0, 2.0], first(products, 400), 0.7));
        let short = first(&self.monomials, self.depth.pick(20, 40));
        let common_terms = first(terms, self.depth.pick(500, 1500));
        factors.extend(combine(short, [1.0, -1.0], common_terms, 0.5));
        let mut factors = distinct(factors, self.depth.pick(20_000, 45_000));
        // The limit must not cost the exponentials.
        factors.par_extend(self.simple_powers.par_iter().flat_map_iter(exponentials));
        factors.par_extend(self.simple_powers.par_iter().map(|a| a.apply(Unary::Exp, 1.0, 0.8)));
        distinct(factors, 120_000)
    }

    /// Distances in space: sums of three squares.
    fn square_triples(&self) -> Vec<Block> {
        if self.depth == Depth::Quick && self.variables.len() <= 5 {
            return vec![];
        }
        distinct(cross(first(&self.square_pairs, 700), &self.squares, |a, b| a.add(1.0, b, 0.0)), 5000)
    }
}

fn first_scales(depth: Depth) -> &'static [f64] {
    &COMMON[..depth.pick(3, 6)]
}
