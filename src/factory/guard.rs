//! Non-Turing-complete scalar guard expression language (inspired by `reharness`).
//!
//! Guards execute strictly between states over in-memory scalars (`config.*`, `data.*`,
//! `retries.*`). Function calls, mutations, and filesystem access are forbidden by grammar.

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Scalar {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<String>),
}

impl Scalar {
    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Int(n) => *n != 0,
            Self::Float(x) => *x != 0.0,
            Self::Str(s) => !s.is_empty(),
            Self::List(v) => !v.is_empty(),
        }
    }

    pub fn as_f64(&self) -> Result<f64> {
        match self {
            Self::Int(n) => Ok(*n as f64),
            Self::Float(x) => Ok(*x),
            Self::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            _ => bail!("Ожидалось число в guard-выражении, получено {self:?}"),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[String]> {
        match self {
            Self::List(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Scalar bus holding only small routing values (`config`, `data`, `retries`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScalarBus {
    #[serde(default)]
    pub config: BTreeMap<String, Scalar>,
    #[serde(default)]
    pub data: BTreeMap<String, Scalar>,
    #[serde(default)]
    pub retries: BTreeMap<String, i64>,
}

impl ScalarBus {
    pub fn get(&self, ns: &str, key: &str) -> Option<Scalar> {
        match ns {
            "config" => self.config.get(key).cloned(),
            "data" => self.data.get(key).cloned(),
            "retries" => Some(Scalar::Int(*self.retries.get(key).unwrap_or(&0))),
            _ => None,
        }
    }

    pub fn set_data(&mut self, key: impl Into<String>, value: Scalar) {
        self.data.insert(key.into(), value);
    }

    pub fn set_config(&mut self, key: impl Into<String>, value: Scalar) {
        self.config.insert(key.into(), value);
    }

    pub fn bump_retry(&mut self, state: &str) -> i64 {
        let entry = self.retries.entry(state.to_owned()).or_insert(0);
        *entry += 1;
        *entry
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Lit(Scalar),
    Var {
        ns: String,
        key: String,
    },
    Not(Box<Expr>),
    Neg(Box<Expr>),
    Bin {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    LParen,
    RParen,
    Bang,
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
}

fn lex(src: &str) -> Result<Vec<Tok>> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'!' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    out.push(Tok::Ne);
                    i += 2;
                } else {
                    out.push(Tok::Bang);
                    i += 1;
                }
            }
            b'=' => {
                ensure!(
                    bytes.get(i + 1) == Some(&b'='),
                    "Присваивание запрещено в guard-выражении (используйте ==)"
                );
                out.push(Tok::Eq);
                i += 2;
            }
            b'&' => {
                ensure!(bytes.get(i + 1) == Some(&b'&'), "Ожидалось &&");
                out.push(Tok::And);
                i += 2;
            }
            b'|' => {
                ensure!(bytes.get(i + 1) == Some(&b'|'), "Ожидалось ||");
                out.push(Tok::Or);
                i += 2;
            }
            b'<' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    out.push(Tok::Le);
                    i += 2;
                } else {
                    out.push(Tok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    out.push(Tok::Ge);
                    i += 2;
                } else {
                    out.push(Tok::Gt);
                    i += 1;
                }
            }
            b'"' | b'\'' => {
                let quote = b;
                i += 1;
                let mut s = String::new();
                while i < bytes.len() && bytes[i] != quote {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                    }
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
                ensure!(i < bytes.len(), "Незакрытая строка в guard");
                i += 1;
                out.push(Tok::Str(s));
            }
            b'0'..=b'9' => {
                let start = i;
                let mut is_float = false;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    if bytes[i] == b'.' {
                        ensure!(!is_float, "Некорректное число в guard");
                        is_float = true;
                    }
                    i += 1;
                }
                let raw = &src[start..i];
                if is_float {
                    out.push(Tok::Float(raw.parse()?));
                } else {
                    out.push(Tok::Int(raw.parse()?));
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'.' | b'-'))
                {
                    i += 1;
                }
                let word = &src[start..i];
                match word {
                    "true" => out.push(Tok::Bool(true)),
                    "false" => out.push(Tok::Bool(false)),
                    "and" => out.push(Tok::And),
                    "or" => out.push(Tok::Or),
                    "not" => out.push(Tok::Bang),
                    _ => out.push(Tok::Ident(word.to_owned())),
                }
            }
            _ => bail!("Недопустимый символ '{}' в guard-выражении", b as char),
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn bump(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Some(Tok::Or)) {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = Expr::Bin {
                op: BinOp::Or,
                left: Box::new(lhs),
                right: Box::new(rhs),
            };
        }
        Ok(lhs)
    }
    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_cmp()?;
        while matches!(self.peek(), Some(Tok::And)) {
            self.bump();
            let rhs = self.parse_cmp()?;
            lhs = Expr::Bin {
                op: BinOp::And,
                left: Box::new(lhs),
                right: Box::new(rhs),
            };
        }
        Ok(lhs)
    }
    fn parse_cmp(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_add()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Eq) => Some(BinOp::Eq),
            Some(Tok::Ne) => Some(BinOp::Ne),
            Some(Tok::Lt) => Some(BinOp::Lt),
            Some(Tok::Le) => Some(BinOp::Le),
            Some(Tok::Gt) => Some(BinOp::Gt),
            Some(Tok::Ge) => Some(BinOp::Ge),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_add()?;
            lhs = Expr::Bin {
                op,
                left: Box::new(lhs),
                right: Box::new(rhs),
            };
        }
        Ok(lhs)
    }
    fn parse_add(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_mul()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Plus) => Some(BinOp::Add),
            Some(Tok::Minus) => Some(BinOp::Sub),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = Expr::Bin {
                op,
                left: Box::new(lhs),
                right: Box::new(rhs),
            };
        }
        Ok(lhs)
    }
    fn parse_mul(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Star) => Some(BinOp::Mul),
            Some(Tok::Slash) => Some(BinOp::Div),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = Expr::Bin {
                op,
                left: Box::new(lhs),
                right: Box::new(rhs),
            };
        }
        Ok(lhs)
    }
    fn parse_unary(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(Tok::Bang) => {
                self.bump();
                Ok(Expr::Not(Box::new(self.parse_unary()?)))
            }
            Some(Tok::Minus) => {
                self.bump();
                Ok(Expr::Neg(Box::new(self.parse_unary()?)))
            }
            _ => self.parse_primary(),
        }
    }
    fn parse_primary(&mut self) -> Result<Expr> {
        match self.bump() {
            Some(Tok::Bool(b)) => Ok(Expr::Lit(Scalar::Bool(b))),
            Some(Tok::Int(n)) => Ok(Expr::Lit(Scalar::Int(n))),
            Some(Tok::Float(x)) => Ok(Expr::Lit(Scalar::Float(x))),
            Some(Tok::Str(s)) => Ok(Expr::Lit(Scalar::Str(s))),
            Some(Tok::Ident(raw)) => {
                ensure!(
                    !matches!(self.peek(), Some(Tok::LParen)),
                    "Вызовы функций запрещены в guard-выражении: {raw}"
                );
                let (ns, key) = raw.split_once('.').ok_or_else(|| {
                    anyhow::anyhow!("Ожидалось пространство имён config.*/data.*/retries.*: {raw}")
                })?;
                ensure!(
                    matches!(ns, "config" | "data" | "retries") && !key.is_empty(),
                    "Разрешены только config.*, data.*, retries.* (получено {raw})"
                );
                Ok(Expr::Var {
                    ns: ns.to_owned(),
                    key: key.to_owned(),
                })
            }
            Some(Tok::LParen) => {
                let inner = self.parse_or()?;
                ensure!(
                    matches!(self.bump(), Some(Tok::RParen)),
                    "Ожидалась закрывающая скобка в guard"
                );
                Ok(inner)
            }
            other => bail!("Неожиданный токен в guard: {other:?}"),
        }
    }
}

pub fn parse(raw: &str) -> Result<Expr> {
    let trimmed = raw.trim().strip_prefix("expr:").unwrap_or(raw).trim();
    let toks = lex(trimmed)?;
    ensure!(!toks.is_empty(), "Пустое guard-выражение");
    let mut p = Parser { toks, pos: 0 };
    let expr = p.parse_or()?;
    ensure!(
        p.pos == p.toks.len(),
        "Лишние токены в конце guard-выражения: {trimmed}"
    );
    Ok(expr)
}

pub fn collect_vars(expr: &Expr, out: &mut BTreeSet<(String, String)>) {
    match expr {
        Expr::Lit(_) => {}
        Expr::Var { ns, key } => {
            out.insert((ns.clone(), key.clone()));
        }
        Expr::Not(e) | Expr::Neg(e) => collect_vars(e, out),
        Expr::Bin { left, right, .. } => {
            collect_vars(left, out);
            collect_vars(right, out);
        }
    }
}

pub fn eval(expr: &Expr, bus: &ScalarBus) -> Result<Scalar> {
    match expr {
        Expr::Lit(s) => Ok(s.clone()),
        Expr::Var { ns, key } => Ok(bus.get(ns, key).unwrap_or(Scalar::Bool(false))),
        Expr::Not(e) => Ok(Scalar::Bool(!eval(e, bus)?.as_bool())),
        Expr::Neg(e) => match eval(e, bus)? {
            Scalar::Int(n) => Ok(Scalar::Int(-n)),
            Scalar::Float(x) => Ok(Scalar::Float(-x)),
            other => bail!("Унарный минус неприменим к {other:?}"),
        },
        Expr::Bin { op, left, right } => match op {
            BinOp::Or => Ok(Scalar::Bool(
                eval(left, bus)?.as_bool() || eval(right, bus)?.as_bool(),
            )),
            BinOp::And => Ok(Scalar::Bool(
                eval(left, bus)?.as_bool() && eval(right, bus)?.as_bool(),
            )),
            BinOp::Eq => Ok(Scalar::Bool(scalars_eq(
                &eval(left, bus)?,
                &eval(right, bus)?,
            ))),
            BinOp::Ne => Ok(Scalar::Bool(!scalars_eq(
                &eval(left, bus)?,
                &eval(right, bus)?,
            ))),
            BinOp::Lt => Ok(Scalar::Bool(
                eval(left, bus)?.as_f64()? < eval(right, bus)?.as_f64()?,
            )),
            BinOp::Le => Ok(Scalar::Bool(
                eval(left, bus)?.as_f64()? <= eval(right, bus)?.as_f64()?,
            )),
            BinOp::Gt => Ok(Scalar::Bool(
                eval(left, bus)?.as_f64()? > eval(right, bus)?.as_f64()?,
            )),
            BinOp::Ge => Ok(Scalar::Bool(
                eval(left, bus)?.as_f64()? >= eval(right, bus)?.as_f64()?,
            )),
            BinOp::Add => Ok(Scalar::Float(
                eval(left, bus)?.as_f64()? + eval(right, bus)?.as_f64()?,
            )),
            BinOp::Sub => Ok(Scalar::Float(
                eval(left, bus)?.as_f64()? - eval(right, bus)?.as_f64()?,
            )),
            BinOp::Mul => Ok(Scalar::Float(
                eval(left, bus)?.as_f64()? * eval(right, bus)?.as_f64()?,
            )),
            BinOp::Div => {
                let denom = eval(right, bus)?.as_f64()?;
                ensure!(denom != 0.0, "Деление на ноль в guard-выражении");
                Ok(Scalar::Float(eval(left, bus)?.as_f64()? / denom))
            }
        },
    }
}

fn scalars_eq(a: &Scalar, b: &Scalar) -> bool {
    match (a, b) {
        (Scalar::Int(x), Scalar::Float(y)) | (Scalar::Float(y), Scalar::Int(x)) => {
            (*x as f64 - *y).abs() < f64::EPSILON
        }
        _ => a == b,
    }
}

pub fn eval_bool(raw: &str, bus: &ScalarBus) -> Result<bool> {
    Ok(eval(&parse(raw)?, bus)?.as_bool())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_evaluates_scalars_and_forbids_calls() {
        let mut bus = ScalarBus::default();
        bus.set_data("blocking", Scalar::Int(2));
        bus.set_data("viable", Scalar::Bool(true));
        bus.set_config("mode", Scalar::Str("deep".into()));
        assert!(eval_bool("data.blocking > 0 && data.viable", &bus).unwrap());
        assert!(eval_bool("expr:config.mode == \"deep\" && retries.qa < 2", &bus).unwrap());
        assert!(!eval_bool("data.blocking == 0 || !data.viable", &bus).unwrap());
        assert!(parse("foo(data.blocking)").is_err());
        assert!(parse("data.blocking = 1").is_err());
        assert!(parse("fs.read").is_err());
    }
}
