//! Qwen4 finding things in an image: the question it answers with boxes, and reading them.
//!
//! Asked to locate a thing, Qwen4 answers in the form its family was trained on: a JSON
//! list of `{"bbox_2d": [left, top, right, bottom], "label": …}`, the edges in thousandths
//! of the image, usually fenced as code. The edges are in another order than Gemma 4's
//! (`models::gemma4::detection`), under another name.

pub use crate::image::Detected;
use serde_json::Value;

/// The question that has the model box `what`.
pub fn question(what: &str) -> String {
    let what = what.trim().trim_end_matches('.');
    format!("Locate {what} in the image. Answer with a JSON list of bbox_2d and label.")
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
                .get("bbox_2d")?
                .as_array()?
                .iter()
                .filter_map(Value::as_f64)
                .map(|edge| edge.clamp(0.0, 1000.0) / 1000.0)
                .collect();
            let &[left, top, right, bottom] = edges.as_slice() else {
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
            "Locate the cup in the image. Answer with a JSON list of bbox_2d and label."
        );
    }

    #[test]
    fn boxes_are_read_from_the_models_own_form_and_nothing_else() {
        // As the model wrote it of a cup, tabs and fence and all.
        let fenced = "```json\n[\n\t{\"bbox_2d\": [142, 37, 706, 775], \"label\": \"cup\"},\n\t\
                      {\"bbox_2d\": [900, 100, 200, 50], \"label\": \"turned\"},\n\t{\"label\": \"no box\"},\n\t\
                      {\"bbox_2d\": [1, 2, 3], \"label\": \"short\"},\n\t\
                      {\"box_2d\": [1, 2, 3, 4], \"label\": \"another family's\"}\n]\n```";
        let found = boxes(fenced);
        assert_eq!(found.len(), 2, "{found:?}");
        assert_eq!(
            found[0],
            Detected {
                label: "cup".into(),
                x0: 0.142,
                y0: 0.037,
                x1: 0.706,
                y1: 0.775
            }
        );
        // Edges given the wrong way round are put right.
        assert_eq!(
            (found[1].x0, found[1].y0, found[1].x1, found[1].y1),
            (0.2, 0.05, 0.9, 0.1)
        );
        for none in [
            "I see a cup on a saucer.",
            "[not json]",
            "{\"bbox_2d\": [1, 2, 3, 4]}",
            "",
        ] {
            assert!(boxes(none).is_empty(), "{none:?}");
        }
    }
}
