//! Small ready-made expressions, with their values on the first rows. The direct search combines them.

use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;

use crate::expr::{Expr, Function, raise};

/// How many rows the search looks at; the constants are always solved on all of them.
pub const SAMPLE: usize = 256;

#[derive(Clone, Copy, PartialEq)]
pub enum Unary {
    Sin,
    Cos,
    Exp,
    /// `exp(x) - 1`
    ExpMinusOne,
    /// `exp(x) + 1`
    ExpPlusOne,
    Tanh,
    Log,
    Sqrt,
    Inverse,
    Square,
    InverseSquare,
    InverseSqrt,
}

impl Unary {
    fn apply(self, x: f64) -> f64 {
        match self {
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Exp => x.exp(),
            Self::ExpMinusOne => x.exp_m1(),
            Self::ExpPlusOne => x.exp() + 1.0,
            Self::Tanh => x.tanh(),
            Self::Log => x.ln(),
            Self::Sqrt => x.sqrt(),
            Self::Inverse => 1.0 / x,
            Self::Square => x * x,
            Self::InverseSquare => 1.0 / (x * x),
            Self::InverseSqrt => 1.0 / x.sqrt(),
        }
    }

    fn build(self, argument: Expr) -> Expr {
        match self {
            Self::Sin => Expr::call(Function::Sin, argument),
            Self::Cos => Expr::call(Function::Cos, argument),
            Self::Exp => Expr::call(Function::Exp, argument),
            Self::ExpMinusOne => Expr::call(Function::Exp, argument).plus(-1.0),
            Self::ExpPlusOne => Expr::call(Function::Exp, argument).plus(1.0),
            Self::Tanh => Expr::call(Function::Tanh, argument),
            Self::Log => Expr::call(Function::Log, argument),
            Self::Sqrt => argument.fixed_power(0.5),
            Self::Inverse => argument.fixed_power(-1.0),
            Self::Square => argument.fixed_power(2.0),
            Self::InverseSquare => argument.fixed_power(-2.0),
            Self::InverseSqrt => argument.fixed_power(0.5).fixed_power(-1.0),
        }
    }

    /// A number inside this function changes more than the scale of the result, so it must be searched.
    fn has_inner_scale(self) -> bool {
        matches!(self, Self::Sin | Self::Cos | Self::Exp | Self::ExpMinusOne | Self::ExpPlusOne | Self::Tanh)
    }
}

/// The expression of a block. Parts are shared: a library holds many thousands of them.
pub enum Node {
    /// A product of powers: column and exponent.
    Monomial(Vec<(usize, f64)>),
    /// `function(scale * inner)`
    Apply(Unary, f64, Arc<Node>),
    /// `shift + scale * inner`
    Affine(f64, f64, Arc<Node>),
    /// `first + scale * second`
    Add(Arc<Node>, f64, Arc<Node>),
    Multiply(Arc<Node>, Arc<Node>),
}

pub fn monomial_value(powers: &[(usize, f64)], row: &[f64]) -> f64 {
    powers.iter().map(|&(column, exponent)| raise(row[column], exponent)).product()
}

pub fn monomial_expr(powers: &[(usize, f64)]) -> Expr {
    Expr::product(powers.iter().map(|&(column, exponent)| Expr::Variable(column).fixed_power(exponent)).collect())
}

impl Node {
    pub fn value(&self, row: &[f64]) -> f64 {
        match self {
            Self::Monomial(powers) => monomial_value(powers, row),
            Self::Apply(function, scale, inner) => function.apply(scale * inner.value(row)),
            Self::Affine(shift, scale, inner) => shift + scale * inner.value(row),
            Self::Add(first, scale, second) => first.value(row) + scale * second.value(row),
            Self::Multiply(first, second) => first.value(row) * second.value(row),
        }
    }

    pub fn to_expr(&self) -> Expr {
        match self {
            Self::Monomial(powers) => monomial_expr(powers),
            Self::Apply(function, scale, inner) => function.build(inner.to_expr().times(*scale)),
            Self::Affine(shift, scale, inner) => inner.to_expr().times(*scale).plus(*shift),
            Self::Add(first, scale, second) => Expr::sum(vec![first.to_expr(), second.to_expr().times(*scale)]),
            Self::Multiply(first, second) => Expr::product(vec![first.to_expr(), second.to_expr()]),
        }
    }

    /// The numbers that least squares cannot find from outside.
    fn inner_numbers(&self, numbers: &mut Vec<f64>) {
        match self {
            Self::Monomial(_) => {}
            Self::Apply(function, scale, inner) => {
                if function.has_inner_scale() {
                    numbers.push(*scale);
                }
                inner.inner_numbers(numbers);
            }
            Self::Affine(shift, _, inner) => {
                numbers.push(*shift);
                inner.inner_numbers(numbers);
            }
            Self::Add(first, scale, second) => {
                numbers.push(*scale);
                first.inner_numbers(numbers);
                second.inner_numbers(numbers);
            }
            Self::Multiply(first, second) => {
                first.inner_numbers(numbers);
                second.inner_numbers(numbers);
            }
        }
    }

    fn with_inner_numbers(&self, numbers: &mut impl Iterator<Item = f64>) -> Arc<Node> {
        let mut next = || numbers.next().expect("one value for every inner number");
        Arc::new(match self {
            Self::Monomial(powers) => Self::Monomial(powers.clone()),
            Self::Apply(function, scale, inner) => {
                let scale = if function.has_inner_scale() { next() } else { *scale };
                Self::Apply(*function, scale, inner.with_inner_numbers(numbers))
            }
            Self::Affine(_, scale, inner) => {
                let shift = next();
                Self::Affine(shift, *scale, inner.with_inner_numbers(numbers))
            }
            Self::Add(first, _, second) => {
                let scale = next();
                let first = first.with_inner_numbers(numbers);
                Self::Add(first, scale, second.with_inner_numbers(numbers))
            }
            Self::Multiply(first, second) => {
                let first = first.with_inner_numbers(numbers);
                Self::Multiply(first, second.with_inner_numbers(numbers))
            }
        })
    }
}

/// An expression with a cost, which grows with its length, and its values on the sample.
#[derive(Clone)]
pub struct Block {
    pub node: Arc<Node>,
    pub cost: f32,
    pub values: Arc<Vec<f64>>,
}

impl Block {
    pub fn new(node: Node, cost: f32, values: Vec<f64>) -> Self {
        Self { node: Arc::new(node), cost, values: Arc::new(values) }
    }

    /// `function(scale * self)`
    pub fn apply(&self, function: Unary, scale: f64, cost: f32) -> Self {
        Self::new(
            Node::Apply(function, scale, self.node.clone()),
            self.cost + cost + if scale == 1.0 { 0.0 } else { 0.7 },
            self.values.iter().map(|x| function.apply(scale * x)).collect(),
        )
    }

    /// `shift + scale * self`
    pub fn affine(&self, shift: f64, scale: f64, cost: f32) -> Self {
        Self::new(
            Node::Affine(shift, scale, self.node.clone()),
            self.cost + cost,
            self.values.iter().map(|x| shift + scale * x).collect(),
        )
    }

    /// `self + scale * other`
    pub fn add(&self, scale: f64, other: &Self, cost: f32) -> Self {
        Self::new(
            Node::Add(self.node.clone(), scale, other.node.clone()),
            self.cost + other.cost + cost,
            self.values.iter().zip(other.values.iter()).map(|(x, y)| x + scale * y).collect(),
        )
    }

    pub fn multiply(&self, other: &Self, cost: f32) -> Self {
        Self::new(
            Node::Multiply(self.node.clone(), other.node.clone()),
            self.cost + other.cost + cost,
            self.values.iter().zip(other.values.iter()).map(|(x, y)| x * y).collect(),
        )
    }

    /// The median size of the values.
    pub fn typical_size(&self) -> f64 {
        let mut sizes: Vec<f64> = self.values.iter().map(|v| v.abs()).filter(|v| v.is_finite() && *v > 0.0).collect();
        sizes.sort_by(f64::total_cmp);
        if sizes.is_empty() { 1.0 } else { sizes[sizes.len() / 2] }
    }

    /// Equal for blocks that are the same up to a factor. `None` for blocks of no use: constant or not finite.
    fn fingerprint(&self) -> Option<(i64, i64)> {
        let values = &self.values;
        if values.iter().any(|v| !v.is_finite()) {
            return None;
        }
        // The sine of whole turns: nothing but rounding errors.
        let wave = matches!(&*self.node, Node::Apply(Unary::Sin | Unary::Cos, ..));
        if wave && values.iter().all(|v| v.abs() < 1e-9) {
            return None;
        }
        let mut sizes: Vec<f64> = values.iter().map(|v| v.abs()).collect();
        sizes.sort_by(f64::total_cmp);
        let mut scale = sizes[SAMPLE / 2];
        if scale == 0.0 {
            scale = sizes.iter().sum::<f64>() / SAMPLE as f64;
        }
        if scale == 0.0 || values.iter().all(|v| (v - values[0]).abs() <= 1e-9 * values[0].abs()) {
            return None;
        }
        let mut keys = [0.0f64; 2];
        for (i, value) in values.iter().enumerate() {
            let value = (value / scale).asinh();
            keys[0] += value * ((i * 7919 % 101) as f64 - 50.3);
            keys[1] += value * ((i * 104_729 % 97) as f64 - 48.7);
        }
        let sign = if keys[0] < 0.0 { -1.0 } else { 1.0 };
        Some(((keys[0] * sign * 1e4).round() as i64, (keys[1] * sign * 1e4).round() as i64))
    }
}

/// The cheapest `limit` blocks, each kept once.
pub fn distinct(mut blocks: Vec<Block>, limit: usize) -> Vec<Block> {
    blocks.par_sort_by(|a, b| a.cost.total_cmp(&b.cost));
    let fingerprints: Vec<_> = blocks.par_iter().map(Block::fingerprint).collect();
    let mut seen = HashSet::new();
    let fresh = blocks.into_iter().zip(fingerprints).filter(|(_, key)| key.is_some_and(|key| seen.insert(key)));
    fresh.map(|(block, _)| block).take(limit).collect()
}

/// Products of powers of the given variables, cheapest first. `exponents` come with their costs.
pub fn monomials(rows: &[Vec<f64>], variables: &[usize], exponents: &[(f64, f32)], limit: usize) -> Vec<Block> {
    struct Listing<'a> {
        variables: &'a [usize],
        exponents: &'a [(f64, f32)],
        most: usize,
        found: Vec<(Vec<(usize, f64)>, f32)>,
    }
    impl Listing<'_> {
        fn extend(&mut self, at: usize, budget: f32, powers: &mut Vec<(usize, f64)>, cost: f32) {
            if self.found.len() > self.most {
                return;
            }
            if at == self.variables.len() {
                if cost > 0.0 {
                    self.found.push((powers.clone(), cost));
                }
                return;
            }
            self.extend(at + 1, budget, powers, cost);
            for &(exponent, extra) in self.exponents {
                if extra <= budget {
                    powers.push((self.variables[at], exponent));
                    self.extend(at + 1, budget - extra, powers, cost + extra);
                    powers.pop();
                }
            }
        }
    }
    let mut found = vec![];
    let mut budget = 1.0;
    while budget < 12.0 && found.len() <= limit {
        let mut listing = Listing { variables, exponents, most: limit * 20, found: vec![] };
        listing.extend(0, budget, &mut vec![], 0.0);
        found = listing.found;
        budget += 0.5;
    }
    found.sort_by(|a, b| a.1.total_cmp(&b.1));
    found.truncate(limit);
    let build = |(powers, cost): (Vec<(usize, f64)>, f32)| {
        let values = rows[..SAMPLE].iter().map(|row| monomial_value(&powers, row)).collect();
        Block::new(Node::Monomial(powers), cost, values)
    };
    found.into_par_iter().map(build).collect()
}

/// Searches the numbers inside the functions, while `fit` solves the outer ones exactly.
///
/// `error` reads the error of a fit. Returns the best fit and how many numbers moved, or `None` if there is
/// nothing to search.
pub fn tune<T>(blocks: &[Block], fit: &dyn Fn(&[Block]) -> Option<T>, error: &dyn Fn(&T) -> f64) -> Option<(T, usize)> {
    let mut start = vec![];
    blocks.iter().for_each(|block| block.node.inner_numbers(&mut start));
    if start.is_empty() || start.len() > 4 {
        return None;
    }
    let with = |numbers: &[f64]| -> Vec<Block> {
        let mut numbers = numbers.iter().copied();
        let change = |block: &Block| Block { node: block.node.with_inner_numbers(&mut numbers), ..block.clone() };
        blocks.iter().map(change).collect()
    };
    let mut best = fit(blocks)?;
    let mut numbers = start.clone();
    let mut steps = vec![0.5; numbers.len()];
    for _ in 0..28 {
        let mut moved = false;
        for i in 0..numbers.len() {
            let mut improved = false;
            for factor in [1.0 + steps[i], 1.0 / (1.0 + steps[i])] {
                let mut trial = numbers.clone();
                trial[i] *= factor;
                if let Some(result) = fit(&with(&trial)).filter(|r| error(r) < error(&best) * (1.0 - 1e-6)) {
                    (best, numbers, improved) = (result, trial, true);
                    break;
                }
            }
            steps[i] *= if improved { 1.3 } else { 0.4 };
            moved |= improved;
        }
        if !moved && steps.iter().all(|step| *step < 1e-4) {
            break;
        }
    }
    let changed = numbers.iter().zip(&start).filter(|(a, b)| a != b).count();
    Some((best, changed))
}
