//! The Python behaviors chat templates rely on, which Rust's standard library does a little
//! differently: what `str.strip()` counts as whitespace, how Jinja's `dictsort` orders keys,
//! how `str()` writes a number, and `str.upper()`.

use serde_json::{Map, Number, Value};

/// Python's `str.isspace`: Unicode whitespace, plus the ASCII separators U+001C..U+001F,
/// which Rust's `char::is_whitespace` does not count.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.strip()`.
pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(is_py_space)
}

/// Python's `str.lstrip()`.
pub(crate) fn strip_start(s: &str) -> &str {
    s.trim_start_matches(is_py_space)
}

/// Python's `str.rstrip()`.
pub(crate) fn strip_end(s: &str) -> &str {
    s.trim_end_matches(is_py_space)
}

/// Python's `str.upper()`. (Rust's agrees but for a few characters Python special-cases;
/// type names in schemas are ASCII.)
pub(crate) fn upper(s: &str) -> String {
    s.to_uppercase()
}

/// Jinja's `dictsort`: by key, case-insensitively (`str.lower()`), keeping the map's order
/// among keys equal but for case.
pub(crate) fn dictsort(map: &Map<String, Value>) -> Vec<(&String, &Value)> {
    let mut items: Vec<_> = map.iter().collect();
    items.sort_by_key(|(k, _)| k.to_lowercase());
    items
}

/// Python's `str()` of a JSON number: an integer as written, a float as `repr` writes it
/// (`3.0`, `0.0001`, `1e-05`, `1e+16`).
pub(crate) fn number(n: &Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    float(n.as_f64().unwrap_or(f64::NAN))
}

/// Python's `repr` of a float: the shortest digits that round-trip, written plainly when the
/// decimal exponent is in -4..16 and in scientific notation otherwise.
pub(crate) fn float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if x == 0.0 {
        return format!("{sign}0.0");
    }
    // Rust's `{:e}` gives the shortest round-trip digits too: "d.ddde<exp>".
    let sci = format!("{:e}", x.abs());
    let (mantissa, exp) = sci.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("an integer exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let point = exp as usize + 1;
            let (int, frac) = if digits.len() > point {
                (digits[..point].to_string(), digits[point..].to_string())
            } else {
                (format!("{digits}{}", "0".repeat(point - digits.len())), "0".to_string())
            };
            format!("{sign}{int}.{frac}")
        } else {
            format!("{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize))
        }
    } else {
        let rest = if digits.len() > 1 {
            format!(".{}", &digits[1..])
        } else {
            String::new()
        };
        let e_sign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{}{rest}e{e_sign}{:02}", &digits[..1], exp.abs())
    }
}

/// Python's `json.dumps(value, ensure_ascii=False)`: `", "` between items, `": "` after a
/// key, keys in the map's own order, floats as `repr` writes them, and text as it is but
/// for what JSON must escape.
pub(crate) fn json_dumps(value: &Value) -> String {
    match value {
        Value::Number(n) => number(n),
        Value::Array(items) => format!("[{}]", items.iter().map(json_dumps).collect::<Vec<_>>().join(", ")),
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), json_dumps(v)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
        // null, true, false, and a string, whose escapes serde_json writes as Python does.
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_read_as_python_writes_them() {
        for (x, py) in [
            (3.0, "3.0"),
            (0.5, "0.5"),
            (21.25, "21.25"),
            (-0.0, "-0.0"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.2345678901234567e19, "1.2345678901234567e+19"),
            (123456.789, "123456.789"),
            (0.1 + 0.2, "0.30000000000000004"),
        ] {
            assert_eq!(float(x), py, "{x:e}");
        }
    }

    #[test]
    fn strip_and_dictsort_follow_python() {
        assert_eq!(strip("\u{1f} a b \n\t"), "a b");
        let map: Map<String, Value> = serde_json::from_str(r#"{"b":1,"A":2,"a":3,"C":4}"#).unwrap();
        let keys: Vec<_> = dictsort(&map).into_iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["A", "a", "b", "C"]);
    }
}
