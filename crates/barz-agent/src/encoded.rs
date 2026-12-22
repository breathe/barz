//! What a model's vision models made of images, kept for as long as the images are.

use crate::Image;
use std::sync::{Arc, Weak};

/// Rows made of an image, or of a video's frames together, found again by the pixels
/// themselves: made once for as long as anyone holds them, and gone after.
///
/// The pixels are held weakly. That keeps none of them in use, and keeps their address
/// theirs until the entry is gone, so another image never passes for one that was freed.
#[derive(Debug)]
pub(crate) struct Encoded<R>(Vec<(Vec<Weak<[u8]>>, R)>);

impl<R: Clone> Encoded<R> {
    pub(crate) fn new() -> Self {
        Encoded(Vec::new())
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn get(&mut self, images: &[Image]) -> Option<R> {
        self.0.retain(|(pixels, _)| pixels.iter().all(|p| p.strong_count() > 0));
        let same = |(pixels, _): &&(Vec<Weak<[u8]>>, R)| {
            pixels.len() == images.len()
                && pixels
                    .iter()
                    .zip(images)
                    .all(|(p, image)| std::ptr::addr_eq(p.as_ptr(), Arc::as_ptr(&image.pixels)))
        };
        self.0.iter().find(same).map(|(_, rows)| rows.clone())
    }

    pub(crate) fn insert(&mut self, images: &[Image], rows: R) {
        let pixels = images.iter().map(|image| Arc::downgrade(&image.pixels)).collect();
        self.0.push((pixels, rows));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(value: u8) -> Image {
        Image::from_rgb(&[value; 300], 10, 10).unwrap()
    }

    #[test]
    fn an_image_is_found_while_it_is_held_and_never_taken_for_another() {
        let mut encoded = Encoded::new();
        let first = image(1);
        encoded.insert(std::slice::from_ref(&first), 1);
        assert_eq!(encoded.get(std::slice::from_ref(&first)), Some(1));
        assert_eq!(encoded.get(&[first.clone(), first.clone()]), None);
        drop(first);
        // Images of the size just freed, which an allocator likes to put in its place.
        for value in 0..100 {
            assert_eq!(encoded.get(&[image(value)]), None);
        }
        assert_eq!(encoded.len(), 0);
    }
}
