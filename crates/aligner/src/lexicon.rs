//! The pronunciation dictionary and how a transcript's words are looked up in it.
//!
//! The dictionary format is Montreal Forced Aligner's (its "Dictionary format" documentation,
//! <https://montreal-forced-aligner.readthedocs.io/en/latest/user_guide/dictionary.html>): one
//! pronunciation per line, tab separated: the word, then optionally its pronunciation probability
//! (largest pronunciation of a word = 1), the probability of silence after it, and the correction
//! factors for silence and for no silence before it, then its phones.
//!
//! A word is looked up lower-cased, with punctuation at its ends removed. One that is not in the
//! dictionary is split at hyphens and at an apostrophe before a clitic the dictionary knows
//! ("ethan's" → "ethan" + "'s"). A part still not found is said as its number words when it is
//! a number ("22" → "twenty two", "1990" → "nineteen ninety", "3rd" → "third", "5%" → "five
//! percent"), or as the dictionary words it is made of when it is a compound ("cupcakes" →
//! "cup" + "cakes", every part at least three letters). Anything else is spoken noise (`spn`), as
//! the aligner's documentation describes for unknown words.

use std::collections::HashMap;

use craft_asr::transcribe::SpeechError;

/// One pronunciation.
#[derive(Clone, Debug, PartialEq)]
pub struct Pron {
    /// Phone ids.
    pub phones: Vec<usize>,
    /// Log pronunciation probability.
    pub log_prob: f32,
    /// Probability of silence after the word.
    pub silence_after: Option<f32>,
    /// Correction factors for silence / no silence before the word.
    pub silence_before: f32,
    pub non_silence_before: f32,
}

/// The dictionary.
#[derive(Clone, Debug, Default)]
pub struct Lexicon {
    words: HashMap<String, Vec<Pron>>,
}

impl Lexicon {
    /// Read a dictionary, with phone names resolved by `phone`.
    pub fn parse(text: &str, phone: &dyn Fn(&str) -> Option<usize>) -> Result<Self, SpeechError> {
        let mut words: HashMap<String, Vec<Pron>> = HashMap::new();
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        for (n, line) in text.lines().enumerate() {
            let line = line.trim_end();
            if line.is_empty() {
                continue;
            }
            let (word, rest): (&str, Vec<&str>) = if line.contains('\t') {
                let mut cols = line.split('\t');
                let Some(word) = cols.next() else { continue };
                (word.trim(), cols.collect())
            } else {
                let mut parts = line.split_whitespace();
                let Some(word) = parts.next() else { continue };
                (word, parts.collect())
            };
            if word.is_empty() || rest.is_empty() {
                continue;
            }
            // the numbers come first; the phones are the last column (or the columns after them)
            let nums: Vec<f32> = rest.iter().map_while(|c| c.trim().parse::<f32>().ok().filter(|v| v.is_finite())).collect();
            let phones_text = rest[nums.len()..].join(" ");
            let phones = phones_text
                .split_whitespace()
                .map(|p| phone(p).ok_or_else(|| SpeechError::Model(format!("dictionary line {}: unknown phone {p}", n + 1))))
                .collect::<Result<Vec<_>, _>>()?;
            if phones.is_empty() {
                continue;
            }
            let clamp_prob = |v: f32, default: f32| if v.is_finite() && v > 0.0 { v } else { default };
            let (prob, after, before, non_before) = match nums.as_slice() {
                [p, a, b, c, ..] => (clamp_prob(*p, 1.0), Some(a.clamp(0.0, 1.0)), clamp_prob(*b, 1.0), clamp_prob(*c, 1.0)),
                [p, a, ..] => (clamp_prob(*p, 1.0), Some(a.clamp(0.0, 1.0)), 1.0, 1.0),
                [p] => (clamp_prob(*p, 1.0), None, 1.0, 1.0),
                [] => (1.0, None, 1.0, 1.0),
            };
            words.entry(word.to_lowercase()).or_default().push(Pron {
                phones,
                log_prob: prob.max(1e-6).ln(),
                silence_after: after,
                silence_before: before,
                non_silence_before: non_before,
            });
        }
        if words.is_empty() {
            return Err(SpeechError::Model("aligner dictionary is empty".into()));
        }
        Ok(Self { words })
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn get(&self, word: &str) -> Option<&[Pron]> {
        self.words.get(word).map(Vec::as_slice)
    }

    /// The dictionary words a transcript word is said as: its own entry, or its parts. `None`
    /// for a part not in the dictionary (said as spoken noise). Empty for a word with no letters
    /// or digits (punctuation only).
    pub fn tokens(&self, word: &str) -> Vec<Option<String>> {
        if word.trim() == filmcraft_project::transcript::FILLER_MARK {
            // Align a `[filler]` placeholder as spoken noise (`spn`), never the noun "filler".
            return vec![None];
        }
        let mut w = clean(word);
        if w.is_empty() {
            return Vec::new();
        }
        if self.words.contains_key(&w) {
            return vec![Some(w)];
        }
        // A leading quote mark on a short single-quoted word ("'no'", "'hi'") is punctuation when
        // the quoted form is not itself a dictionary clitic.
        if let Some(stripped) = w.strip_prefix('\'')
            && !stripped.is_empty()
        {
            w = stripped.to_string();
            if self.words.contains_key(&w) {
                return vec![Some(w)];
            }
        }
        let mut out = Vec::new();
        for raw_part in w.split(['-', '\u{2013}', '\u{2014}']).map(clean).filter(|p| !p.is_empty()) {
            let part = if self.words.contains_key(&raw_part) {
                raw_part
            } else if let Some(s) = raw_part.strip_prefix('\'')
                && !s.is_empty()
            {
                s.to_string()
            } else {
                raw_part
            };
            if self.words.contains_key(&part) {
                out.push(Some(part));
                continue;
            }
            if let Some(said) = self.spelled(&part) {
                out.extend(said.into_iter().map(Some));
                continue;
            }
            if let Some(parts) = self.split_clitic(&part) {
                out.extend(parts.into_iter().map(Some));
            } else {
                out.push(None);
            }
        }
        out
    }

    fn split_clitic(&self, part: &str) -> Option<Vec<String>> {
        // Explicit "n't" contraction ("mustn't" → "must" + "n't") when the dict has "n't".
        if let Some(stem) = part.strip_suffix("n't")
            && !stem.is_empty()
            && self.words.contains_key("n't")
            && self.words.contains_key(stem)
        {
            return Some(vec![stem.to_string(), "n't".to_string()]);
        }
        // Dictionary stem + apostrophe clitic ("father's" → "father" + "'s", never re-decomposed).
        for (i, _) in part.char_indices().filter(|(_, c)| *c == '\'') {
            let (stem, clitic) = (&part[..i], &part[i..]);
            if !stem.is_empty() && self.words.contains_key(stem) && self.words.contains_key(clitic) {
                return Some(vec![stem.to_string(), clitic.to_string()]);
            }
        }
        // Number stem + apostrophe clitic ("1's" → "one" + "'s"), only if all number words exist.
        for (i, _) in part.char_indices().filter(|(_, c)| *c == '\'') {
            let (stem, clitic) = (&part[..i], &part[i..]);
            if self.words.contains_key(clitic)
                && let Some(mut said) = number_words(stem).filter(|w| w.iter().all(|w| self.words.contains_key(w)))
            {
                said.push(clitic.to_string());
                return Some(said);
            }
        }
        None
    }
}

impl Lexicon {
    /// A word not in the dictionary said as dictionary words: a number's words, or the words of
    /// a compound.
    fn spelled(&self, part: &str) -> Option<Vec<String>> {
        if let Some(w) = number_words(part).filter(|w| w.iter().all(|w| self.words.contains_key(w))) {
            return Some(w);
        }
        self.compound(part)
    }

    /// `part` as two or three dictionary words of at least three letters each, preferring the
    /// fewest parts and then the longest first part.
    fn compound(&self, part: &str) -> Option<Vec<String>> {
        if !part.chars().all(char::is_alphabetic) {
            return None;
        }
        let chars: Vec<char> = part.chars().collect();
        let word = |a: usize, b: usize| -> Option<String> {
            let w: String = chars[a..b].iter().collect();
            (b - a >= 3 && self.words.contains_key(&w)).then_some(w)
        };
        let n = chars.len();
        for i in (3..n.saturating_sub(2)).rev() {
            if let (Some(a), Some(b)) = (word(0, i), word(i, n)) {
                return Some(vec![a, b]);
            }
        }
        for i in (3..n.saturating_sub(5)).rev() {
            for j in (i + 3..n.saturating_sub(2)).rev() {
                if let (Some(a), Some(b), Some(c)) = (word(0, i), word(i, j), word(j, n)) {
                    return Some(vec![a, b, c]);
                }
            }
        }
        None
    }
}

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

/// The words of a number below a million, as said in English.
fn cardinal(n: u64, out: &mut Vec<String>) {
    let push = |out: &mut Vec<String>, s: &str| out.push(s.to_string());
    if n >= 1000 {
        cardinal(n / 1000, out);
        push(out, "thousand");
        if !n.is_multiple_of(1000) {
            cardinal(n % 1000, out);
        }
    } else if n >= 100 {
        push(out, ONES[(n / 100) as usize]);
        push(out, "hundred");
        if !n.is_multiple_of(100) {
            cardinal(n % 100, out);
        }
    } else if n >= 20 {
        push(out, TENS[(n / 10) as usize]);
        if !n.is_multiple_of(10) {
            push(out, ONES[(n % 10) as usize]);
        }
    } else {
        push(out, ONES[n as usize]);
    }
}

/// The words a number is said as: "22" → "twenty two"; a year from 1100 to 1999 or 2010 to
/// 2099 in two halves ("1990" → "nineteen ninety"); "3rd" → "third"; "5%" → "five percent".
/// Digits may be grouped with commas. `None` for anything else.
pub fn number_words(text: &str) -> Option<Vec<String>> {
    let (digits, suffix) = text.split_at(text.find(|c: char| !(c.is_ascii_digit() || c == ',')).unwrap_or(text.len()));
    let plain: String = digits.chars().filter(|c| *c != ',').collect();
    if plain.is_empty() || plain.len() > 6 || digits.starts_with(',') || (digits.contains(',') && !digits.split(',').skip(1).all(|g| g.len() == 3)) {
        return None;
    }
    let n: u64 = plain.parse().ok()?;
    let mut out = Vec::new();
    let year = suffix.is_empty() && plain.len() == 4 && !digits.contains(',') && ((1100..2000).contains(&n) || (2010..2100).contains(&n));
    if year {
        cardinal(n / 100, &mut out);
        match n % 100 {
            0 => out.push("hundred".into()),
            r @ 1..=9 => {
                out.push("oh".into());
                cardinal(r, &mut out);
            }
            r => cardinal(r, &mut out),
        }
    } else {
        cardinal(n, &mut out);
    }
    match suffix {
        "" => {}
        "%" => out.push("percent".into()),
        "st" | "nd" | "rd" | "th" => {
            let last = out.pop()?;
            let ord = match last.as_str() {
                "one" => "first".to_string(),
                "two" => "second".into(),
                "three" => "third".into(),
                "five" => "fifth".into(),
                "eight" => "eighth".into(),
                "nine" => "ninth".into(),
                "twelve" => "twelfth".into(),
                w if w.ends_with('y') => format!("{}ieth", &w[..w.len() - 1]),
                w => format!("{w}th"),
            };
            out.push(ord);
        }
        _ => return None,
    }
    Some(out)
}

/// A word as it is looked up: lower case, curly apostrophes made straight, punctuation removed
/// from its ends (an apostrophe that starts a clitic, as in "'s", and a trailing "%" after a
/// digit, as in "5%", are kept).
pub fn clean(word: &str) -> String {
    let w = word.to_lowercase().replace('\u{2019}', "'");
    let keep = |c: char| c.is_alphanumeric();
    let start = w.find(|c: char| keep(c) || c == '\'').unwrap_or(w.len());
    let mut end = w.rfind(keep).map(|i| i + w[i..].chars().next().map_or(1, char::len_utf8)).unwrap_or(start);
    if end > start && w[end..].starts_with('%') && w[..end].ends_with(|c: char| c.is_ascii_digit()) {
        end += 1;
    }
    if end <= start {
        return String::new();
    }
    let s = &w[start..end];
    // a quote mark at the start ("'hello") is punctuation unless the rest is a short clitic
    s.strip_prefix('\'').filter(|r| r.len() > 3).map_or_else(|| s.to_string(), str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lex() -> Lexicon {
        let phones = ["AH0", "Z", "IY1", "TH", "N", "HH", "L", "OW1", "D", "EH1", "R"];
        let dict = "hello\t0.5\t0.1\t1.2\t0.9\tHH AH0 L OW1\nhello\t1.0\t0.2\t1.0\t1.0\tHH EH1 L OW1\n's\t0.99\t0.18\t0.03\t1.36\tZ\nthere\tD EH1 R\nethan\tIY1 TH AH0 N\n";
        Lexicon::parse(dict, &|p| phones.iter().position(|x| *x == p).map(|i| i + 3)).unwrap()
    }

    #[test]
    fn a_dictionary_line_gives_its_probabilities_and_phones() {
        let l = lex();
        let h = l.get("hello").unwrap();
        assert_eq!(h.len(), 2);
        assert!((h[0].log_prob - 0.5f32.ln()).abs() < 1e-6);
        assert_eq!(h[0].silence_after, Some(0.1));
        assert_eq!((h[0].silence_before, h[0].non_silence_before), (1.2, 0.9));
        assert_eq!(h[1].phones, [8, 12, 9, 10]);
        // a line with phones only
        assert_eq!(l.get("there").unwrap()[0].log_prob, 0.0);
        assert_eq!(l.get("there").unwrap()[0].silence_after, None);
    }

    #[test]
    fn numbers_are_said_as_words() {
        let w = |t: &str| number_words(t).map(|v| v.join(" "));
        assert_eq!(w("22").as_deref(), Some("twenty two"));
        assert_eq!(w("10").as_deref(), Some("ten"));
        assert_eq!(w("1,250").as_deref(), Some("one thousand two hundred fifty"));
        assert_eq!(w("1990").as_deref(), Some("nineteen ninety"));
        assert_eq!(w("1905").as_deref(), Some("nineteen oh five"));
        assert_eq!(w("2024").as_deref(), Some("twenty twenty four"));
        assert_eq!(w("2000").as_deref(), Some("two thousand"));
        assert_eq!(w("3rd").as_deref(), Some("third"));
        assert_eq!(w("21st").as_deref(), Some("twenty first"));
        assert_eq!(w("40th").as_deref(), Some("fortieth"));
        assert_eq!(w("5%").as_deref(), Some("five percent"));
        assert_eq!(w("1,25"), None);
        assert_eq!(w("abc"), None);
        assert_eq!(w("12ab"), None);
    }

    #[test]
    fn compounds_and_numbers_not_in_the_dictionary_are_said_as_dictionary_words() {
        let phones = ["K", "AH1", "P", "EY1", "S", "T", "UW1", "W", "N", "Z"];
        let dict = "cup\tK AH1 P\ncakes\tK EY1 K S\ntwo\tT UW1\none\tW AH1 N\n's\tZ\n";
        let l = Lexicon::parse(dict, &|p| phones.iter().position(|x| *x == p)).unwrap();
        let s = |v: &[&str]| v.iter().map(|w| Some(w.to_string())).collect::<Vec<_>>();
        assert_eq!(l.tokens("Cupcakes"), s(&["cup", "cakes"]));
        assert_eq!(l.tokens("2"), s(&["two"]));
        assert_eq!(l.tokens("1's"), s(&["one", "'s"]));
        // a part shorter than three letters is not taken: "cupa" is noise
        assert_eq!(l.tokens("cupa"), [None]);
        // a number whose words are not all in the dictionary is noise
        assert_eq!(l.tokens("3"), [None]);
    }

    #[test]
    fn words_are_cleaned_split_and_unknown_parts_are_noise() {
        let l = lex();
        assert_eq!(l.tokens("Hello,"), [Some("hello".to_string())]);
        assert_eq!(l.tokens("\u{201c}There!\u{201d}"), [Some("there".to_string())]);
        assert_eq!(l.tokens("Ethan\u{2019}s"), [Some("ethan".to_string()), Some("'s".to_string())]);
        assert_eq!(l.tokens("hello-there"), [Some("hello".to_string()), Some("there".to_string())]);
        assert_eq!(l.tokens("Zyx"), [None]);
        assert_eq!(l.tokens("--"), Vec::<Option<String>>::new());
        assert_eq!(l.tokens("[filler]"), [None]);
        assert_eq!(l.tokens("'hello'"), [Some("hello".to_string())]);
    }

    #[test]
    fn clitic_split_keeps_dictionary_stems_and_handles_nt_percent_and_short_quotes() {
        let phones = ["F", "AA1", "DH", "ER0", "AE1", "T", "HH", "Z", "M", "AH1", "S", "N", "V", "AY1", "P", "EH1", "OW1"];
        let dict = "father\tF AA1 DH ER0\nfat\tF AE1 T\nher\tHH ER0\n's\tZ\nmust\tM AH1 S T\nn't\tN T\nfive\tF AY1 V\npercent\tP ER0 S EH1 N T\nno\tN OW1\n";
        let l = Lexicon::parse(dict, &|p| phones.iter().position(|x| *x == p).map(|i| i + 3)).unwrap();
        let s = |v: &[&str]| v.iter().map(|w| Some(w.to_string())).collect::<Vec<_>>();
        // "father" is in the dict: must NOT be decomposed into "fat" + "her"
        assert_eq!(l.tokens("father's"), s(&["father", "'s"]));
        assert_eq!(l.tokens("mustn't"), s(&["must", "n't"]));
        assert_eq!(l.tokens("5%"), s(&["five", "percent"]));
        assert_eq!(l.tokens("'no'"), s(&["no"]));
        assert_eq!(number_words(",250"), None);
        assert_eq!(number_words("1990%").map(|v| v.join(" ")).as_deref(), Some("one thousand nine hundred ninety percent"));
    }
}
