//! Каналы доставки PORF: Email-рассылки с Double Opt-In и сегментами, и Telegram Bot.

mod email;
mod telegram;

pub use email::*;
pub use telegram::*;
