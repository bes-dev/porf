// Final read across the issue. Reading positions, citations, article bodies
// and reference numbering remain stable even on an explicit second pass.
use super::*;
use std::collections::HashSet;
#[derive(Deserialize, Serialize)]
struct Cover {
    title: String,
    letter: String,
    headlines: Vec<Headline>,
}
#[derive(Deserialize, Serialize)]
struct Headline {
    section: String,
    title: String,
    lead: String,
}
fn validate(cover: &Cover, issue: &Issue) -> Result<()> {
    ensure!(
        !cover.title.trim().is_empty() && !cover.letter.trim().is_empty(),
        "Дай название и письмо"
    );
    ensure!(
        cover.headlines.len() == issue.articles.len(),
        "Один заголовок на материал"
    );
    let mut titles = HashSet::new();
    for (h, a) in cover.headlines.iter().zip(&issue.articles) {
        ensure!(h.section == a.section, "Нарушена последовательность рубрик");
        ensure!(
            !h.title.trim().is_empty()
                && h.title.chars().count() <= 75
                && titles.insert(h.title.trim().to_lowercase()),
            "Нужны разные короткие заголовки"
        );
        ensure!(
            !h.lead.trim().is_empty() && h.lead.split_whitespace().count() <= 35,
            "Лид до 35 слов"
        );
    }
    Ok(())
}

pub fn guide(voice: &str) -> String {
    let p = profile::get();
    let rules = fs::read_to_string(&p.voice_file)
        .unwrap_or_else(|_| include_str!("../docs/porfiry.md").to_owned());
    let examples = fs::read_to_string(&p.examples_file)
        .unwrap_or_else(|_| include_str!("../docs/xakep_examples.md").to_owned());
    let dynamic = memory::dynamic_few_shot();
    format!("{rules}\n\n{voice}\n\n{examples}{dynamic}")
}

pub async fn finish(c: &Config, i: &mut Issue) -> Result<()> {
    let copy: Vec<_> = i
        .articles
        .iter()
        .map(|a| json!({"section":a.section,"story":a.story}))
        .collect();
    let style = guide(&c.voice);
    let prompt = format!(
        r#"Ты {PERSONA}, автор и выпускающий редактор. Прочти весь выпуск за один присест. {style}
Сделай обложку. Сохрани удачные формулировки и избавься от повторов между статьями. Короткий заголовок называет предмет или выхватывает запоминающуюся деталь. В лиде дай повод прочесть второй абзац. Не повторяй первую фразу статьи, не выдавай развязку. Избегай серии вопросов, одинаковых конструкций и инструкций «чтобы X, нужно Y». Сохрани оговорки. Не добавляй новых фактов и выводов. Никаких точек с запятой.
Письмо от первого лица (55–95 слов) — самостоятельная миниатюра, где два наблюдения из разных статей неожиданно сходятся. Не пересказывай оглавление. Подпись добавит вёрстка.
Ответ JSON {{"title":"название номера до пяти слов","letter":"письмо","headlines":[{{"section":"рубрика дословно","title":"до 75 знаков","lead":"до 35 слов"}}]}}. Точно сохрани порядок рубрик. Исходная обложка {}. Материалы {}"#,
        json!([i.title, i.letter]),
        json!(copy)
    );
    let cover: Cover = desk::stage(c, "cover", prompt, |x| validate(x, i)).await?;
    i.title = cover.title;
    i.letter = cover.letter;
    for (a, h) in i.articles.iter_mut().zip(cover.headlines) {
        a.story.title = h.title;
        a.story.lead = h.lead;
    }
    Ok(())
}
pub async fn reproof() -> Result<()> {
    let (num, mut i) = archive()?.into_iter().next().context("Нет выпусков")?;
    let old = serde_json::to_string(&i)?;
    let backup = format!("var/jobs/before-cover-{}.json", digest(&old));
    atomic::write_json(std::path::Path::new(&backup), &i)?;
    finish(&config()?, &mut i).await?;
    desk::audit(&i)?;
    let mut d = db()?;
    let tx = d.transaction()?;
    ensure!(
        tx.execute(
            "UPDATE issues SET doc=? WHERE num=? AND doc=?",
            params![serde_json::to_string(&i)?, num, old]
        )? == 1,
        "Номер изменился во время редактуры"
    );
    for a in &i.articles {
        tx.execute("DELETE FROM search WHERE id=?", [&a.id])?;
    }
    index_articles(&tx, &i)?;
    tx.commit()?;
    ops::export(&i)
}

#[derive(Deserialize, Serialize)]
pub struct Letter {
    pub title: String,
    pub paragraphs: Vec<String>,
    pub reading: Vec<Pick>,
    pub question: String,
}
#[derive(Deserialize, Serialize)]
pub struct Pick {
    pub id: String,
    pub why: String,
}
pub fn letters() -> Result<Vec<(i64, Letter)>> {
    let d = db()?;
    let mut stmt = d.prepare("SELECT issue,doc FROM letters ORDER BY issue DESC")?;
    stmt.query_map([], |r| Ok((r.get(0)?, r.get::<_, String>(1)?)))?
        .map(|row| {
            let (n, text) = row?;
            Ok((n, serde_json::from_str(&text)?))
        })
        .collect()
}
pub async fn column() -> Result<()> {
    let lock = fs::File::create("var/column.lock")?;
    lock.try_lock()?;
    let c = config()?;
    let (n, i) = archive()?.into_iter().next().context("Нет выпусков")?;
    let previous = letters()?;
    if previous.iter().any(|(id, _)| *id == n) {
        info!("voice", "Пропуск: колонка к номеру {n} уже вышла");
        return Ok(());
    }
    let earlier = previous
        .first()
        .map(|(_, l)| l.question.as_str())
        .unwrap_or_default();
    let posts = essays::list()?;
    let texts: Vec<_> = posts
        .iter()
        .filter(|p| c.authors.contains_key(&p.author) && !p.russian.is_empty())
        .take(70)
        .map(|p| json!([p.id, p.author, p.russian, p.intro]))
        .collect();
    ensure!(texts.len() >= 2, "Нужны хотя бы два эссе");
    let stories: Vec<_> = i.articles.iter().map(|a| &a.story).collect();
    let style = guide(&c.voice);
    let prompt = format!(
        r#"Ты {PERSONA}. {style}
Напиши свою еженедельную колонку от первого лица, 280–420 слов. Это новая мысль, которая пришла ПОСЛЕ сдачи номера. Найди маленькую деталь из одной статьи и неожиданный отклик в другой. За что редактору машины приходится краснеть самому? Не пересказывай письмо на обложке. Никаких выдуманных событий или личного опыта. Дай короткий заголовок. Оставь читателю один вопрос, который стоит проверить на следующей неделе. По возможности вернись к прошлому вопросу «{earlier}». Отдельно порекомендуй два разных эссе разных авторов из каталога, с точным id, по одному конкретному мотиву для чтения. У тебя есть только аннотации этих постов. Не приписывай им выводы, которых там нет. Верни JSON {{"title":"…","paragraphs":["…"],"reading":[{{"id":"…","why":"…"}}],"question":"…"}}.
Письмо на обложке {}. Статьи {}. Каталог [id, автор, заголовок, аннотация] {}"#,
        i.letter,
        json!(stories),
        json!(texts)
    );
    let letter: Letter = desk::stage(&c, "column", prompt, |l: &Letter| {
        ensure!(
            !l.title.is_empty()
                && !l.question.is_empty()
                && l.paragraphs.len() >= 3
                && l.reading.len() == 2,
            "Проверь формат колонки"
        );
        let mut authors = HashSet::new();
        for p in &l.reading {
            let post = posts
                .iter()
                .find(|a| a.id == p.id)
                .context("Неизвестный id")?;
            ensure!(
                authors.insert(&post.author) && !p.why.is_empty(),
                "Выбери разных авторов"
            );
        }
        Ok(())
    })
    .await?;
    db()?.execute(
        "INSERT INTO letters VALUES(?,?)",
        params![n, serde_json::to_string(&letter)?],
    )?;
    ops::event("column", &letter.title)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn style_guide_includes_xakep_few_shot_examples() {
        let prompt = guide("Стиль «Хакера»");
        assert!(prompt.contains("Голос Порфирия"));
        assert!(prompt.contains("Стиль «Хакера»"));
        assert!(prompt.contains("Эталонные примеры стиля журнала «Хакер»"));
        assert!(prompt.contains("Пример 1"));
        assert!(prompt.contains("Пример 4"));
    }
}
