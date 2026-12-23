//! Formulas as trees: building, writing, evaluating and differentiating them.

use std::slice::Iter;

/// The functions that a formula may have. Roots are powers.
#[allow(missing_docs)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Function {
    Sin,
    Cos,
    Exp,
    Log,
    Tanh,
    Abs,
    Asin,
    Acos,
}

impl Function {
    pub(crate) fn apply(self, x: f64) -> f64 {
        match self {
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Exp => x.exp(),
            Self::Log => x.ln(),
            Self::Tanh => x.tanh(),
            Self::Abs => x.abs(),
            Self::Asin => x.asin(),
            Self::Acos => x.acos(),
        }
    }

    /// The derivative at `x`, where the function is worth `y`.
    fn slope(self, x: f64, y: f64) -> f64 {
        match self {
            Self::Sin => x.cos(),
            Self::Cos => -x.sin(),
            Self::Exp => y,
            Self::Log => 1.0 / x,
            Self::Tanh => 1.0 - y * y,
            Self::Abs => x.signum(),
            Self::Asin => 1.0 / (1.0 - x * x).sqrt(),
            Self::Acos => -1.0 / (1.0 - x * x).sqrt(),
        }
    }

    /// The name in Python's `math` and in NumPy, except for `arcsin` and `arccos`, which only NumPy has.
    fn name(self) -> &'static str {
        match self {
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Tanh => "tanh",
            Self::Abs => "abs",
            Self::Asin => "arcsin",
            Self::Acos => "arccos",
        }
    }
}

/// A formula. Build it with [`Expr::sum`], [`Expr::product`], [`Expr::power`] and [`Expr::call`], which simplify.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A number.
    Number(f64),
    /// The position of an input column.
    Variable(usize),
    /// A function of an expression.
    Call(Function, Box<Expr>),
    /// Terms added up; a number among them stands first.
    Sum(Vec<Expr>),
    /// Factors multiplied; a number among them stands first.
    Product(Vec<Expr>),
    /// `base ** exponent`
    Power {
        /// What is raised.
        base: Box<Expr>,
        /// The exponent.
        exponent: f64,
        /// The exponent was fitted to the data like any other number.
        free: bool,
    },
}

use Expr::{Call, Number, Power, Product, Sum, Variable};

/// `x` to the power of `exponent`, exact for the common ones.
pub(crate) fn raise(x: f64, exponent: f64) -> f64 {
    if exponent == 1.0 {
        x
    } else if exponent == -1.0 {
        1.0 / x
    } else if exponent == 2.0 {
        x * x
    } else if exponent == 0.5 {
        x.sqrt()
    } else if exponent.fract() == 0.0 && exponent.abs() < 30.0 {
        x.powi(exponent as i32)
    } else {
        x.powf(exponent)
    }
}

impl Expr {
    /// Adds the terms, joining nested sums and numbers.
    pub fn sum(terms: Vec<Expr>) -> Expr {
        let (mut number, mut rest) = (0.0, vec![]);
        for term in terms {
            match term {
                Number(value) => number += value,
                Sum(inner) => {
                    for term in inner {
                        if let Number(value) = term { number += value } else { rest.push(term) }
                    }
                }
                term => rest.push(term),
            }
        }
        if rest.is_empty() {
            return Number(number);
        }
        if number != 0.0 {
            rest.insert(0, Number(number));
        }
        if rest.len() == 1 { rest.remove(0) } else { Sum(rest) }
    }

    /// Multiplies the factors, joining nested products, numbers and powers of the same variable.
    pub fn product(factors: Vec<Expr>) -> Expr {
        let (mut number, mut rest) = (1.0, vec![]);
        for factor in factors {
            match factor {
                Number(value) => number *= value,
                Product(inner) => {
                    for factor in inner {
                        if let Number(value) = factor { number *= value } else { rest.push(factor) }
                    }
                }
                factor => rest.push(factor),
            }
        }
        if rest.is_empty() || number == 0.0 {
            return Number(number);
        }
        let mut joined: Vec<Expr> = vec![];
        for factor in rest {
            let Some((variable, exponent)) = factor.as_variable_power() else {
                joined.push(factor);
                continue;
            };
            let same = |other: &Expr| other.as_variable_power().is_some_and(|(v, _)| v == variable);
            let Some(at) = joined.iter().position(same) else {
                joined.push(factor);
                continue;
            };
            let total = exponent + joined[at].as_variable_power().map_or(0.0, |(_, e)| e);
            if total == 0.0 {
                joined.remove(at);
            } else {
                joined[at] = Expr::power(Variable(variable), total, false);
            }
        }
        if joined.is_empty() {
            return Number(number);
        }
        if number != 1.0 {
            joined.insert(0, Number(number));
        }
        if joined.len() == 1 { joined.remove(0) } else { Product(joined) }
    }

    /// `base ** exponent`. The fit may move the exponent when `free`.
    pub fn power(base: Expr, exponent: f64, free: bool) -> Expr {
        if exponent == 0.0 {
            return Number(1.0);
        }
        if exponent == 1.0 && !free {
            return base;
        }
        match base {
            Number(value) => Number(value.powf(exponent)),
            Power { base, exponent: inner, free: false } if exponent.fract() == 0.0 && inner.fract() == 0.0 => {
                Expr::power(*base, inner * exponent, free)
            }
            base => Power { base: Box::new(base), exponent, free },
        }
    }

    /// `function(argument)`
    pub fn call(function: Function, argument: Expr) -> Expr {
        match argument {
            Number(value) => Number(function.apply(value)),
            Power { base, exponent: 0.5, free: false } if function == Function::Log => {
                Expr::product(vec![Number(0.5), Expr::call(Function::Log, *base)])
            }
            argument => Call(function, Box::new(argument)),
        }
    }

    /// `factor * self`
    pub(crate) fn times(self, factor: f64) -> Expr {
        Expr::product(vec![Number(factor), self])
    }

    /// `self + number`
    pub(crate) fn plus(self, number: f64) -> Expr {
        Expr::sum(vec![Number(number), self])
    }

    pub(crate) fn fixed_power(self, exponent: f64) -> Expr {
        Expr::power(self, exponent, false)
    }

    fn as_variable_power(&self) -> Option<(usize, f64)> {
        match self {
            Variable(i) => Some((*i, 1.0)),
            Power { base, exponent, free: false } => match **base {
                Variable(i) => Some((i, *exponent)),
                _ => None,
            },
            _ => None,
        }
    }

    fn is_divisor(&self) -> bool {
        matches!(self, Power { exponent: -1.0, .. })
    }

    fn children(&self) -> &[Expr] {
        match self {
            Number(_) | Variable(_) => &[],
            Call(_, inner) | Power { base: inner, .. } => std::slice::from_ref(inner),
            Sum(parts) | Product(parts) => parts,
        }
    }

    /// Length in symbols: numbers, variables, functions and operators count one each.
    pub fn size(&self) -> usize {
        let inner: usize = self.children().iter().map(Expr::size).sum();
        match self {
            Number(_) | Variable(_) => 1,
            Call(..) => 1 + inner,
            Sum(terms) => inner + terms.len() - 1,
            Product(factors) => {
                let divisors = factors.iter().filter(|f| f.is_divisor()).count();
                inner + factors.len() - 1 - 2 * divisors.min(factors.len() - 1)
            }
            Power { exponent, .. } => inner + if *exponent == 2.0 || *exponent == 0.5 { 1 } else { 2 },
        }
    }

    pub(crate) fn count_nodes(&self) -> usize {
        1 + self.children().iter().map(Expr::count_nodes).sum::<usize>()
    }

    /// Has an exponent so large that the formula is of no use outside the data.
    pub(crate) fn is_steep(&self) -> bool {
        matches!(self, Power { exponent, .. } if exponent.abs() > 6.0) || self.children().iter().any(Expr::is_steep)
    }

    pub(crate) fn has_function(&self) -> bool {
        matches!(self, Call(..)) || self.children().iter().any(Expr::has_function)
    }

    /// The formula without the values of its numbers: equal for formulas that a fit would make the same.
    pub(crate) fn shape(&self) -> String {
        match self {
            Number(_) => "k".into(),
            Variable(i) => format!("v{i}"),
            Call(function, inner) => format!("{}({})", function.name(), inner.shape()),
            Power { base, free: true, .. } => format!("({})^k", base.shape()),
            Power { base, exponent, .. } => format!("({})^{exponent}", base.shape()),
            Sum(parts) | Product(parts) => {
                let mut shapes: Vec<String> = parts.iter().map(Expr::shape).collect();
                shapes.sort();
                format!("({})", shapes.join(if matches!(self, Sum(_)) { "+" } else { "*" }))
            }
        }
    }

    /// The formula with the node at position `at` (counted from the root, parents first) replaced by `edit(node)`.
    pub(crate) fn replace_at(&self, at: usize, edit: &dyn Fn(&Expr) -> Expr) -> Expr {
        fn walk(expr: &Expr, next: &mut usize, at: usize, edit: &dyn Fn(&Expr) -> Expr) -> Expr {
            let position = *next;
            *next += 1;
            if position == at {
                *next += expr.count_nodes() - 1;
                return edit(expr);
            }
            let mut all = |parts: &[Expr]| parts.iter().map(|part| walk(part, next, at, edit)).collect::<Vec<_>>();
            match expr {
                Number(_) | Variable(_) => expr.clone(),
                Call(function, inner) => Expr::call(*function, walk(inner, next, at, edit)),
                Power { base, exponent, free } => Expr::power(walk(base, next, at, edit), *exponent, *free),
                Sum(terms) => Expr::sum(all(terms)),
                Product(factors) => Expr::product(all(factors)),
            }
        }
        walk(self, &mut 0, at, edit)
    }

    /// The same formula built again: drops what does nothing since a number became 0 or 1, and opens brackets
    /// around products.
    pub(crate) fn rebuilt(&self) -> Expr {
        let all = |parts: &[Expr]| parts.iter().map(Expr::rebuilt).collect();
        match self {
            Number(_) | Variable(_) => self.clone(),
            Call(Function::Abs, inner) => match inner.rebuilt() {
                inner if inner.is_never_negative() => inner,
                inner => Expr::call(Function::Abs, inner),
            },
            Call(function, inner) => Expr::call(*function, inner.rebuilt()),
            Power { base, exponent, free } => {
                let free = *free && (exponent * 2.0).fract() != 0.0;
                match base.rebuilt() {
                    // Only whole powers: the root of a square is not the number itself.
                    Product(factors) if exponent.fract() == 0.0 => {
                        Expr::product(factors.into_iter().map(|factor| factor.fixed_power(*exponent)).collect())
                    }
                    Call(Function::Exp, inner) => Expr::call(Function::Exp, inner.times(*exponent)),
                    base => Expr::power(base, *exponent, free),
                }
            }
            Sum(terms) => Expr::sum(all(terms)),
            Product(factors) => Expr::product(all(factors)),
        }
    }

    fn is_never_negative(&self) -> bool {
        match self {
            Call(Function::Exp | Function::Abs, _) => true,
            Power { exponent, .. } => exponent % 2.0 == 0.0 || exponent.fract() != 0.0,
            Number(value) => *value >= 0.0,
            _ => false,
        }
    }

    /// Every node, parents first, as [`Expr::replace_at`] counts them.
    pub(crate) fn nodes(&self) -> Vec<&Expr> {
        let mut nodes = vec![self];
        for child in self.children() {
            nodes.extend(child.nodes());
        }
        nodes
    }

    /// The numbers that a fit may move, in the order that [`Expr::set_numbers`] reads them.
    pub(crate) fn numbers(&self) -> Vec<f64> {
        fn walk(expr: &Expr, numbers: &mut Vec<f64>) {
            if let Number(value) = expr {
                numbers.push(*value);
            }
            expr.children().iter().for_each(|child| walk(child, numbers));
            if let Power { exponent, free: true, .. } = expr {
                numbers.push(*exponent);
            }
        }
        let mut numbers = vec![];
        walk(self, &mut numbers);
        numbers
    }

    pub(crate) fn with_numbers(&self, numbers: &[f64]) -> Expr {
        fn walk(expr: &mut Expr, numbers: &mut Iter<f64>) {
            match expr {
                Number(value) => *value = *numbers.next().expect("one value for every number"),
                Variable(_) => {}
                Call(_, inner) => walk(inner, numbers),
                Power { base, exponent, free } => {
                    walk(base, numbers);
                    if *free {
                        *exponent = *numbers.next().expect("one value for every number");
                    }
                }
                Sum(parts) | Product(parts) => parts.iter_mut().for_each(|part| walk(part, numbers)),
            }
        }
        let mut changed = self.clone();
        walk(&mut changed, &mut numbers.iter());
        changed
    }

    /// The value of the formula on every row of the input columns.
    pub fn evaluate(&self, columns: &[Vec<f64>], rows: usize) -> Vec<f64> {
        self.evaluate_nodes(columns, rows).swap_remove(0)
    }

    /// The values of every node, parents first.
    pub(crate) fn evaluate_nodes(&self, columns: &[Vec<f64>], rows: usize) -> Vec<Vec<f64>> {
        fn walk(expr: &Expr, columns: &[Vec<f64>], rows: usize, out: &mut Vec<Vec<f64>>) -> usize {
            let position = out.len();
            out.push(vec![]);
            let inner: Vec<usize> = expr.children().iter().map(|child| walk(child, columns, rows, out)).collect();
            let gather = |start: f64, join: fn(f64, f64) -> f64| {
                let mut total = vec![start; rows];
                for &i in &inner {
                    total.iter_mut().zip(&out[i]).for_each(|(t, v)| *t = join(*t, *v));
                }
                total
            };
            out[position] = match expr {
                Number(value) => vec![*value; rows],
                Variable(i) => columns[*i].clone(),
                Call(function, _) => out[inner[0]].iter().map(|v| function.apply(*v)).collect(),
                Power { exponent, .. } => out[inner[0]].iter().map(|v| raise(*v, *exponent)).collect(),
                Sum(_) => gather(0.0, |a, b| a + b),
                Product(_) => gather(1.0, |a, b| a * b),
            };
            position
        }
        let mut out = vec![];
        walk(self, columns, rows, &mut out);
        out
    }

    /// How the result moves with each node and with each number, on every row.
    pub(crate) fn differentiate(&self, values: &[Vec<f64>]) -> Slopes {
        let mut slopes = Slopes { nodes: vec![vec![]; values.len()], numbers: vec![] };
        slopes.visit(self, &mut 0, values, vec![1.0; values[0].len()]);
        slopes
    }

    /// The formula as Python would write it, with the given names for the columns.
    pub fn to_text(&self, names: &[String]) -> String {
        match self {
            Number(value) => number_text(*value),
            Variable(i) => names[*i].clone(),
            Call(function, inner) => format!("{}({})", function.name(), inner.to_text(names)),
            Power { base, exponent: 0.5, .. } => format!("sqrt({})", base.to_text(names)),
            Power { exponent, .. } if *exponent < 0.0 => format!("1/{}", self.divisor_text(names)),
            Power { base, exponent, .. } => format!("{}**{}", base.to_factor(names), number_text(*exponent)),
            Sum(terms) => {
                // The number stands first in the tree, but reads better at the end.
                let split = usize::from(matches!(terms[0], Number(_)));
                let mut text = terms[split].to_text(names);
                for term in terms[split + 1..].iter().chain(&terms[..split]) {
                    match term.negated() {
                        Some(positive) => text += &format!(" - {}", positive.to_text(names)),
                        None => text += &format!(" + {}", term.to_text(names)),
                    }
                }
                text
            }
            Product(factors) => {
                let is_below = |factor: &&Expr| matches!(factor, Power { exponent, .. } if *exponent < 0.0);
                let (below, above): (Vec<&Expr>, Vec<&Expr>) = factors.iter().partition(is_below);
                let write = |f: &&Expr| if matches!(f, Sum(_)) { f.to_factor(names) } else { f.to_text(names) };
                let (minus, above) = match above.split_first() {
                    Some((Number(-1.0), rest)) if !rest.is_empty() => ("-", rest),
                    _ => ("", &above[..]),
                };
                let mut text = minus.to_string() + &above.iter().map(write).collect::<Vec<_>>().join("*");
                if above.is_empty() {
                    text.push('1');
                }
                for divisor in below {
                    text += &format!("/{}", divisor.divisor_text(names));
                }
                text
            }
        }
    }

    /// For a power with a negative exponent, the text of its inverse.
    fn divisor_text(&self, names: &[String]) -> String {
        match self {
            Power { base, exponent, .. } => match -exponent {
                1.0 => base.to_factor(names),
                0.5 => format!("sqrt({})", base.to_text(names)),
                positive => format!("{}**{}", base.to_factor(names), number_text(positive)),
            },
            other => other.to_factor(names),
        }
    }

    /// Text that can be a divisor or the base of a power.
    fn to_factor(&self, names: &[String]) -> String {
        let alone = match self {
            Variable(_) | Call(..) | Power { exponent: 0.5, .. } => true,
            Number(value) => *value >= 0.0,
            _ => false,
        };
        if alone { self.to_text(names) } else { format!("({})", self.to_text(names)) }
    }

    /// The same term without its minus sign, if it has one in front.
    fn negated(&self) -> Option<Expr> {
        match self {
            Number(value) if *value < 0.0 => Some(Number(-value)),
            Product(factors) => match factors[0] {
                Number(value) if value < 0.0 => Some(self.clone().times(-1.0)),
                _ => None,
            },
            _ => None,
        }
    }
}

fn number_text(value: f64) -> String {
    let whole = value.fract() == 0.0 && value.abs() < 1e6;
    if whole { format!("{value}") } else { format!("{value:?}") }
}

/// Derivatives of the result: with respect to every node, parents first, and to every free number.
pub(crate) struct Slopes {
    pub nodes: Vec<Vec<f64>>,
    pub numbers: Vec<Vec<f64>>,
}

impl Slopes {
    /// `slope` is the derivative of the result with respect to `expr`, the node at `next`.
    fn visit(&mut self, expr: &Expr, next: &mut usize, values: &[Vec<f64>], slope: Vec<f64>) {
        let position = *next;
        *next += 1;
        let rows = 0..slope.len();
        match expr {
            Number(_) => self.numbers.push(slope.clone()),
            Variable(_) => {}
            Call(function, inner) => {
                let (x, y) = (&values[position + 1], &values[position]);
                let deeper = rows.map(|r| slope[r] * function.slope(x[r], y[r])).collect();
                self.visit(inner, next, values, deeper);
            }
            Power { base, exponent, free } => {
                let (x, y) = (&values[position + 1], &values[position]);
                let deeper = rows.clone().map(|r| slope[r] * exponent * raise(x[r], exponent - 1.0)).collect();
                self.visit(base, next, values, deeper);
                if *free {
                    let log = |r: usize| if x[r] > 0.0 { slope[r] * y[r] * x[r].ln() } else { 0.0 };
                    self.numbers.push(rows.map(log).collect());
                }
            }
            Sum(terms) => terms.iter().for_each(|term| self.visit(term, next, values, slope.clone())),
            Product(factors) => {
                let mut starts = vec![];
                let mut start = position + 1;
                for factor in factors {
                    starts.push(start);
                    start += factor.count_nodes();
                }
                for (i, factor) in factors.iter().enumerate() {
                    let mut deeper = slope.clone();
                    for (_, &other) in starts.iter().enumerate().filter(|(j, _)| *j != i) {
                        deeper.iter_mut().zip(&values[other]).for_each(|(d, v)| *d *= v);
                    }
                    self.visit(factor, next, values, deeper);
                }
            }
        }
        self.nodes[position] = slope;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> Vec<String> {
        vec!["x".into(), "y".into()]
    }

    fn x() -> Expr {
        Variable(0)
    }

    fn y() -> Expr {
        Variable(1)
    }

    #[test]
    fn building_simplifies() {
        assert_eq!(Expr::sum(vec![x(), Number(2.0), Expr::sum(vec![Number(-2.0), y()])]), Sum(vec![x(), y()]));
        assert_eq!(Expr::product(vec![x(), x().fixed_power(2.0), x().fixed_power(-3.0)]), Number(1.0));
        assert_eq!(x().fixed_power(2.0).fixed_power(-1.0), x().fixed_power(-2.0));
        let root = Expr::call(Function::Log, x().fixed_power(0.5));
        assert_eq!(root, Expr::call(Function::Log, x()).times(0.5));
    }

    #[test]
    fn the_root_of_a_square_is_kept() {
        assert_eq!(x().fixed_power(2.0).fixed_power(0.5).evaluate(&[vec![-3.0]], 1), [3.0]);
    }

    #[test]
    fn writes_python() {
        let ratio = Expr::product(vec![Number(2.5), x(), Expr::sum(vec![x(), y()]).fixed_power(-1.0)]);
        assert_eq!(ratio.to_text(&names()), "2.5*x/(x + y)");
        let difference = Expr::sum(vec![x().fixed_power(2.0), y().times(-3.0), Number(-0.5)]);
        assert_eq!(difference.to_text(&names()), "x**2 - 3*y - 0.5");
        let law = Expr::product(vec![Number(9.8), x().fixed_power(-2.0), y(), x().plus(1.0).fixed_power(-0.5)]);
        assert_eq!(law.to_text(&names()), "9.8*y/x**2/sqrt(x + 1)");
        assert_eq!(x().fixed_power(-0.5).to_text(&names()), "1/sqrt(x)");
        assert_eq!(Expr::product(vec![x(), y()]).fixed_power(-1.0).to_text(&names()), "1/(x*y)");
    }

    #[test]
    fn size_counts_symbols() {
        let ratio = Expr::product(vec![Number(2.5), x(), y().fixed_power(-1.0)]);
        assert_eq!(ratio.size(), 5); // 2.5 * x / y
        assert_eq!(x().fixed_power(2.0).size(), 2);
    }

    #[test]
    fn slopes_match_small_steps() {
        let inner = Expr::sum(vec![x().times(1.3), y().fixed_power(2.0)]);
        let expr = Expr::product(vec![
            Number(0.7),
            Expr::call(Function::Sin, inner.clone()),
            Expr::power(inner, 1.7, true),
            Expr::call(Function::Tanh, y()),
        ]);
        let columns = [vec![0.3, 0.8], vec![0.5, 1.1]];
        let slopes = expr.differentiate(&expr.evaluate_nodes(&columns, 2));
        let numbers = expr.numbers();
        assert_eq!(slopes.numbers.len(), numbers.len());
        for (i, column) in slopes.numbers.iter().enumerate() {
            let moved = |step: f64| {
                let mut numbers = numbers.clone();
                numbers[i] += step;
                expr.with_numbers(&numbers).evaluate(&columns, 2)
            };
            let (above, below) = (moved(1e-6), moved(-1e-6));
            for row in 0..2 {
                assert!((column[row] - (above[row] - below[row]) / 2e-6).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn rebuilding_removes_what_does_nothing() {
        let expr = Sum(vec![Number(0.0), Product(vec![Number(1.0), Expr::power(x(), 1.0, true)])]);
        assert_eq!(expr.rebuilt(), x());
        let quotient = Expr::product(vec![Number(2.0), x(), y().fixed_power(-1.0)]).fixed_power(-1.0);
        assert_eq!(quotient.rebuilt().to_text(&names()), "0.5*y/x");
        let decay = Expr::power(Expr::call(Function::Abs, Expr::call(Function::Exp, x())), -0.5, false);
        assert_eq!(decay.rebuilt().to_text(&names()), "exp(-0.5*x)");
        assert_eq!(x().times(-1.0).to_text(&names()), "-x");
    }

    #[test]
    fn replaces_one_node() {
        let expr = Expr::sum(vec![x(), y().times(2.0)]);
        let position = expr.nodes().iter().position(|node| **node == y()).unwrap();
        assert_eq!(expr.replace_at(position, &|_| x()).to_text(&names()), "x + 2*x");
    }
}
