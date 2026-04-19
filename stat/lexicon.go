package main

// 字典法情感分析（與 nlp/app.py 中的 classify_text 行為一致）
// 移植目的：避免 stat 在寫入路徑跨服務呼叫 NLP 即可同步算出 sentiment_label / score。

import (
	"regexp"
	"sort"
	"strings"
	"unicode"
)

var positiveWordsEN = []string{
	"good", "great", "excellent", "love", "awesome", "happy", "amazing",
	"nice", "best", "positive", "fast", "smooth", "reliable",
}

var positiveWordsZH = []string{
	"好", "很好", "優秀", "喜歡", "讚", "開心", "高興",
	"棒", "最佳", "正面", "快速", "順暢", "可靠", "滿意", "推薦",
}

var negativeWordsEN = []string{
	"bad", "terrible", "awful", "hate", "worst", "slow", "bug", "bugs",
	"issue", "issues", "angry", "broken", "negative", "expensive",
}

var negativeWordsZH = []string{
	"差", "糟糕", "很糟", "討厭", "最差", "慢", "錯誤", "問題",
	"生氣", "壞掉", "負面", "昂貴", "失望", "卡頓",
}

var negationWords = []string{
	"not", "never", "no", "hardly",
	"不", "沒", "無", "未", "別", "不是",
}

// 預先建好集合與 longest-match 排序的 CJK 詞表，避免每次推論重建
var (
	positiveSet  map[string]bool
	negativeSet  map[string]bool
	negationSet  map[string]bool
	cjkLexTerms  []string // 依長度由長到短排序
	hanRegex     = regexp.MustCompile(`^[\p{Han}]+$`)
	tokenPattern = regexp.MustCompile(`[a-zA-Z']+|[\p{Han}]+`)
)

func init() {
	positiveSet = toSet(append(append([]string{}, positiveWordsEN...), positiveWordsZH...))
	negativeSet = toSet(append(append([]string{}, negativeWordsEN...), negativeWordsZH...))
	negationSet = toSet(negationWords)

	terms := append([]string{}, positiveWordsZH...)
	terms = append(terms, negativeWordsZH...)
	for _, w := range negationWords {
		if hasHan(w) {
			terms = append(terms, w)
		}
	}
	sort.Slice(terms, func(i, j int) bool { return len([]rune(terms[i])) > len([]rune(terms[j])) })
	cjkLexTerms = terms
}

func toSet(items []string) map[string]bool {
	s := make(map[string]bool, len(items))
	for _, w := range items {
		s[w] = true
	}
	return s
}

func hasHan(s string) bool {
	for _, r := range s {
		if unicode.Is(unicode.Han, r) {
			return true
		}
	}
	return false
}

func isHanOnly(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !unicode.Is(unicode.Han, r) {
			return false
		}
	}
	return true
}

// tokenizeForLexicon 對應 nlp/app.py 的 tokenize()：
// 切出英文/中文片段，CJK 片段再做 longest-match 詞典切詞。
func tokenizeForLexicon(text string) []string {
	raws := tokenPattern.FindAllString(strings.ToLower(text), -1)
	tokens := make([]string, 0, len(raws)*2)
	for _, r := range raws {
		if isHanOnly(r) {
			tokens = append(tokens, tokenizeCJKSegment(r)...)
		} else {
			tokens = append(tokens, r)
		}
	}
	return tokens
}

func tokenizeCJKSegment(segment string) []string {
	runes := []rune(segment)
	tokens := []string{}
	idx := 0
	for idx < len(runes) {
		matched := ""
		for _, term := range cjkLexTerms {
			tr := []rune(term)
			if idx+len(tr) > len(runes) {
				continue
			}
			if string(runes[idx:idx+len(tr)]) == term {
				matched = term
				break
			}
		}
		if matched != "" {
			tokens = append(tokens, matched)
			idx += len([]rune(matched))
		} else {
			tokens = append(tokens, string(runes[idx]))
			idx++
		}
	}
	return tokens
}

// classifyText 對應 nlp/app.py 的 classify_text()：
// 累計符號分數，>0 positive, <0 negative, 0 neutral。
// 否定處理：滑動窗口大小 2，若前兩 token 任一為否定詞，則反轉極性。
func classifyText(text string) (string, int) {
	tokens := tokenizeForLexicon(text)
	score := 0
	prev := []string{"", ""}

	for _, t := range tokens {
		isNegated := negationSet[prev[0]] || negationSet[prev[1]]
		switch {
		case positiveSet[t]:
			if isNegated {
				score--
			} else {
				score++
			}
		case negativeSet[t]:
			if isNegated {
				score++
			} else {
				score--
			}
		}
		prev = []string{prev[1], t}
	}

	switch {
	case score > 0:
		return "positive", score
	case score < 0:
		return "negative", score
	default:
		return "neutral", score
	}
}
