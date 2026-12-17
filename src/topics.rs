use crate::prelude::*;

#[derive(Clone, Deserialize, Serialize)]
pub struct Topic {
    pub name: String,
    pub question: String,
    pub query: String,
    pub keywords: Vec<String>,
}
impl Topic {
    pub fn matches(&self, text: &str) -> bool {
        let lower = text.to_lowercase();
        self.keywords
            .iter()
            .any(|k| lower.contains(&k.to_lowercase()))
    }
}
pub fn next(c: &Config) -> Result<Option<&Topic>> {
    if c.topics.is_empty() {
        return Ok(None);
    }
    let mut counts = vec![0; c.topics.len()];
    for (_, issue) in archive()? {
        for a in issue.articles {
            if let Some(idx) = c.topics.iter().position(|t| t.name == a.section) {
                counts[idx] += 1;
            }
        }
    }
    Ok(least_covered(&counts).map(|i| &c.topics[i]))
}
fn least_covered(counts: &[usize]) -> Option<usize> {
    counts
        .iter()
        .enumerate()
        .min_by_key(|(_, n)| *n)
        .map(|(i, _)| i)
}
pub fn prepare(c: &mut Config) -> Result<()> {
    if let Some(t) = next(c)?.cloned() {
        c.sections.push(t.name.clone());
        c.articles += 1;
        c.interests.push_str(&format!("\nСпециальная рубрика «{}». Вопрос редактора — {} Найди подтверждения и конкурирующее объяснение. Напиши самостоятельную историю с опорой на доступные свидетельства.",t.name,t.question));
        c.searches.insert(0, t.query);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seven_distinct_angles() -> Result<()> {
        let c: Config = toml::from_str(include_str!("../magazine.toml"))?;
        assert_eq!(c.topics.len(), 7);
        assert_eq!(c.authors.len(), 15);
        assert!(c.topics[0].matches("Effective Context Engineering"));
        let mut counts = vec![0; c.topics.len()];
        for i in 0..14 {
            let idx = least_covered(&counts).unwrap();
            assert_eq!(idx, i % 7);
            counts[idx] += 1;
        }
        Ok(())
    }
}
