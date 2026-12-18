//! Gemma 4 finding things in an image: the question it answers with boxes, and reading them.
//!
//! Asked to "detect" a thing, Gemma 4 answers in a form it was trained on: a JSON list of
//! `{"box_2d": [top, left, bottom, right], "label": …}`, the edges in thousandths of the
//! image. It places a box far better so than written as a tool call's four arguments (a cup
//! overlapped 0.90 of its true box against 0.72 at best; docs/design.md, the camera app), so
//! this is the family's own form for boxes, beside its chat and tool-call formats.

use serde_json::Value;

/// A box the model placed, in fractions of the image: 0 at its left and top, 1 at its right
/// and bottom.
#[derive(Debug, Clone, PartialEq)]
pub struct Detected {
    pub label: String,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

/// The question that has the model box `what`. "Detect the cup." alone is answered with
/// boxes; an unusual thing to detect ("the three ornaments on the tree") was answered in
/// prose instead, on a phone, so the form is asked for too.
pub fn question(what: &str) -> String {
    let what = what.trim().trim_end_matches('.');
    format!("Detect {what}. Answer with a JSON list of box_2d and label.")
}

/// The boxes in a model's answer to [`question`], which it may fence as code or put words
/// before. Anything in the list that is not a box is left out; an answer with no such list
/// has no boxes.
pub fn boxes(answer: &str) -> Vec<Detected> {
    let (Some(open), Some(close)) = (answer.find('['), answer.rfind(']')) else {
        return Vec::new();
    };
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&answer[open..=close.max(open)]) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let edges: Vec<f64> = item
                .get("box_2d")?
                .as_array()?
                .iter()
                .filter_map(Value::as_f64)
                .map(|edge| edge.clamp(0.0, 1000.0) / 1000.0)
                .collect();
            let &[top, left, bottom, right] = edges.as_slice() else {
                return None;
            };
            Some(Detected {
                label: item
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                x0: left.min(right),
                y0: top.min(bottom),
                x1: left.max(right),
                y1: top.max(bottom),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_question_names_the_thing_and_the_form() {
        assert_eq!(
            question(" the cup. "),
            "Detect the cup. Answer with a JSON list of box_2d and label."
        );
    }

    #[test]
    fn boxes_are_read_from_the_models_own_form_and_nothing_else() {
        let fenced = "Here:\n```json\n[\n  {\"box_2d\": [43, 283, 713, 713], \"label\": \"the cup\"},\n  \
                      {\"box_2d\": [900, 100, 200, 50], \"label\": \"turned\"},\n  {\"label\": \"no box\"},\n  \
                      {\"box_2d\": [1, 2, 3], \"label\": \"short\"}\n]\n```";
        let found = boxes(fenced);
        assert_eq!(found.len(), 2, "{found:?}");
        assert_eq!(
            found[0],
            Detected {
                label: "the cup".into(),
                x0: 0.283,
                y0: 0.043,
                x1: 0.713,
                y1: 0.713
            }
        );
        // Edges given the wrong way round are put right.
        assert_eq!(
            (found[1].x0, found[1].y0, found[1].x1, found[1].y1),
            (0.05, 0.2, 0.1, 0.9)
        );
        for none in [
            "I see a cup on a saucer.",
            "[not json]",
            "{\"box_2d\": [1, 2, 3, 4]}",
            "",
        ] {
            assert!(boxes(none).is_empty(), "{none:?}");
        }
    }
}
