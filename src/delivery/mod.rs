//! Каналы доставки PORF: Email-рассылки с Double Opt-In и сегментами, EPUB3-генератор и Telegram Bot.

mod email;
mod epub;
mod telegram;

pub use email::*;
pub use epub::*;
pub use telegram::*;
