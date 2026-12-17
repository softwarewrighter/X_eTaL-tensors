//! The notation read (docs/shape-rules.md): an entry begins at the left
//! margin, its further lines are indented, `#` begins a comment line.

use crate::functions;
use crate::rule::{Axis, Cond, Expr, Form, Gives, Op, Order, Rule, Takes};

/// The rules in `text`, or the first error with its line.
pub fn parse(text: &str) -> Result<Vec<Rule>, String> {
    let mut entries: Vec<(usize, String)> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        match (line.starts_with(' '), entries.last_mut()) {
            (true, Some((_, entry))) => {
                entry.push(' ');
                entry.push_str(line.trim());
            }
            (true, None) => return Err(format!("line {}: an entry begins at the left margin", i + 1)),
            (false, _) => entries.push((i + 1, line.to_string())),
        }
    }
    let mut rules: Vec<Rule> = Vec::new();
    for (line, entry) in entries {
        let rule = rule(&entry).map_err(|e| format!("line {line}: {e}"))?;
        if rules.iter().any(|r| r.name == rule.name) {
            return Err(format!("line {line}: {} has a rule already", rule.name));
        }
        rules.push(rule);
    }
    Ok(rules)
}

fn rule(entry: &str) -> Result<Rule, String> {
    let (name, rest) = entry.split_once(" : ").ok_or("an entry is NAME : OPERANDS -> RESULT")?;
    let mut p = Parser { tokens: tokens(rest)?, at: 0 };
    let mut forms = vec![p.form()?];
    while p.take("|") {
        forms.push(p.form()?);
    }
    if let Some(t) = p.peek() {
        return Err(format!("{t} is not expected here"));
    }
    if forms.iter().any(|f| f.takes.len() != forms[0].takes.len()) {
        return Err("every form takes as many operands".to_string());
    }
    Ok(Rule { name: name.trim().to_string(), forms })
}

const SYMBOLS: [&str; 19] =
    ["->", "<=", ">=", "[", "]", "(", ")", "<", ">", "=", ",", "|", "*", "+", "-", "/", "_", ":", "."];

fn tokens(text: &str) -> Result<Vec<String>, String> {
    let (mut out, mut rest) = (Vec::new(), text.trim_start());
    while let Some(c) = rest.chars().next() {
        let word = rest.find(|c: char| !c.is_ascii_alphanumeric()).unwrap_or(rest.len());
        let n = match word {
            0 => match SYMBOLS.iter().find(|s| rest.starts_with(**s)) {
                Some(s) => s.len(),
                None => return Err(format!("{c} is not part of the notation")),
            },
            n => n,
        };
        out.push(rest[..n].to_string());
        rest = rest[n..].trim_start();
    }
    Ok(out)
}

struct Parser {
    tokens: Vec<String>,
    at: usize,
}

impl Parser {
    fn peek(&self) -> Option<&str> {
        self.tokens.get(self.at).map(String::as_str)
    }

    fn take(&mut self, token: &str) -> bool {
        let found = self.peek() == Some(token);
        self.at += usize::from(found);
        found
    }

    fn need(&mut self, token: &str) -> Result<(), String> {
        match self.take(token) {
            true => Ok(()),
            false => Err(format!("{token} is expected, not {}", self.peek().unwrap_or("the end"))),
        }
    }

    /// A name or a number.
    fn word(&mut self) -> Option<String> {
        let word = self.peek().filter(|t| t.starts_with(|c: char| c.is_ascii_alphanumeric()))?.to_string();
        self.at += 1;
        Some(word)
    }

    /// `ITEM, ITEM CLOSE`, or `CLOSE` at once.
    fn items<T>(&mut self, close: &str, mut item: impl FnMut(&mut Self) -> Result<T, String>) -> Result<Vec<T>, String> {
        let mut out = Vec::new();
        if self.take(close) {
            return Ok(out);
        }
        loop {
            out.push(item(self)?);
            if self.take(close) {
                return Ok(out);
            }
            self.need(",")?;
        }
    }

    fn form(&mut self) -> Result<Form, String> {
        let mut takes = Vec::new();
        while !self.take("->") {
            takes.push(self.takes()?);
        }
        if takes.is_empty() {
            return Err("an export takes an operand".to_string());
        }
        let gives = self.gives()?;
        let mut conds = Vec::new();
        if self.take("where") {
            conds.push(self.cond()?);
            while self.take(",") {
                conds.push(self.cond()?);
            }
        }
        let form = Form { takes, gives, conds };
        form.named()?;
        Ok(form)
    }

    fn takes(&mut self) -> Result<Takes, String> {
        if self.take("_") {
            return Ok(Takes::Any);
        }
        if self.take("(") {
            return Ok(Takes::Tuple(self.items(")", Self::takes)?));
        }
        if self.take("<") {
            return Ok(Takes::Array { shape: None, value: Some(self.axes(">")?) });
        }
        if self.take("[") {
            let shape = Some(self.axes("]")?);
            let value = match self.take("=") {
                true => {
                    self.need("<")?;
                    Some(self.axes(">")?)
                }
                false => None,
            };
            return Ok(Takes::Array { shape, value });
        }
        let name = self.word().ok_or_else(|| format!("an operand is expected, not {}", self.peek().unwrap_or("the end")))?;
        Ok(Takes::Whole(name))
    }

    fn axes(&mut self, close: &str) -> Result<Vec<Axis>, String> {
        let axes = self.items(close, |p| {
            if p.take("_") {
                return Ok(Axis::Any);
            }
            let run = p.take("*");
            let word = p.word().ok_or("a name or a number is expected")?;
            Ok(match (run, word.parse()) {
                (true, _) => Axis::Run(word),
                (false, Ok(n)) => Axis::Num(n),
                (false, Err(_)) => Axis::Name(word),
            })
        })?;
        match axes.iter().filter(|a| matches!(a, Axis::Run(_))).count() {
            0 | 1 => Ok(axes),
            _ => Err("a shape has one * run at most".to_string()),
        }
    }

    fn gives(&mut self) -> Result<Gives, String> {
        if self.take("_") {
            return Ok(Gives::Any);
        }
        if self.take("(") {
            return Ok(Gives::Tuple(self.items(")", Self::gives)?));
        }
        if self.take("[") {
            let shape = self.items("]", Self::item)?;
            let value = match self.take("=") {
                true => {
                    self.need("<")?;
                    Some(self.items(">", Self::item)?)
                }
                false => None,
            };
            return Ok(Gives::Array { shape, value });
        }
        self.word().map(Gives::Whole).ok_or_else(|| "a result is expected after ->".to_string())
    }

    /// An item of a result's shape or value: `E`, or `*E` for a list's.
    fn item(&mut self) -> Result<Expr, String> {
        match self.take("*") {
            true => Ok(Expr::Run(Box::new(self.expr()?))),
            false => self.expr(),
        }
    }

    fn expr(&mut self) -> Result<Expr, String> {
        let mut e = self.term()?;
        loop {
            let op = match self.peek() {
                Some("+") => Op::Add,
                Some("-") => Op::Sub,
                _ => return Ok(e),
            };
            self.at += 1;
            e = Expr::Op(op, Box::new(e), Box::new(self.term()?));
        }
    }

    fn term(&mut self) -> Result<Expr, String> {
        let mut e = self.atom()?;
        loop {
            let op = match self.peek() {
                Some("*") => Op::Mul,
                Some("/") => Op::Div,
                _ => return Ok(e),
            };
            self.at += 1;
            e = Expr::Op(op, Box::new(e), Box::new(self.atom()?));
        }
    }

    fn atom(&mut self) -> Result<Expr, String> {
        if self.take("_") {
            return Ok(Expr::Any);
        }
        if self.take("(") {
            let e = self.expr()?;
            self.need(")")?;
            return Ok(e);
        }
        let word = self.word().ok_or("a number, a name or a function is expected")?;
        if let Ok(n) = word.parse() {
            return Ok(Expr::Num(n));
        }
        if !self.take("(") {
            return Ok(Expr::Name(word));
        }
        let args = self.items(")", Self::expr)?;
        match functions::arity(&word) {
            Some(n) if n.contains(&args.len()) => Ok(Expr::Call(word, args)),
            Some(_) => Err(format!("{word} does not take {} operands", args.len())),
            None => Err(format!("there is no function {word}")),
        }
    }

    fn cond(&mut self) -> Result<Cond, String> {
        let left = self.expr()?;
        let order = match self.peek() {
            Some("=") => Order::Equal,
            Some("<=") => Order::AtMost,
            Some(">=") => Order::AtLeast,
            _ => return Ok(Cond::Holds(left)),
        };
        self.at += 1;
        Ok(Cond::Compare(order, left, self.expr()?))
    }
}

impl Form {
    /// Every name used is one an operand gives.
    fn named(&self) -> Result<(), String> {
        let (mut given, mut used) = (Vec::new(), Vec::new());
        self.takes.iter().for_each(|t| names_taken(t, &mut given));
        names_given(&self.gives, &mut used);
        for c in &self.conds {
            match c {
                Cond::Compare(_, a, b) => [a, b].into_iter().for_each(|e| names_in(e, &mut used)),
                Cond::Holds(e) => names_in(e, &mut used),
            }
        }
        match used.iter().find(|n| !given.contains(n)) {
            Some(n) => Err(format!("no operand gives {n}")),
            None => Ok(()),
        }
    }
}

fn names_taken(t: &Takes, out: &mut Vec<String>) {
    match t {
        Takes::Any => {}
        Takes::Whole(n) => out.push(n.clone()),
        Takes::Tuple(parts) => parts.iter().for_each(|p| names_taken(p, out)),
        Takes::Array { shape, value } => {
            for axis in shape.iter().chain(value).flatten() {
                if let Axis::Name(n) | Axis::Run(n) = axis {
                    out.push(n.clone());
                }
            }
        }
    }
}

fn names_given(g: &Gives, out: &mut Vec<String>) {
    match g {
        Gives::Any => {}
        Gives::Whole(n) => out.push(n.clone()),
        Gives::Tuple(parts) => parts.iter().for_each(|p| names_given(p, out)),
        Gives::Array { shape, value } => shape.iter().chain(value.iter().flatten()).for_each(|e| names_in(e, out)),
    }
}

fn names_in(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Any | Expr::Num(_) => {}
        Expr::Name(n) => out.push(n.clone()),
        Expr::Run(e) => names_in(e, out),
        Expr::Op(_, a, b) => [a, b].into_iter().for_each(|e| names_in(e, out)),
        Expr::Call(_, args) => args.iter().for_each(|e| names_in(e, out)),
    }
}
