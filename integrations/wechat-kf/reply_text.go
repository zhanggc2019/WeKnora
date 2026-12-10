package main

import (
	"regexp"
	"strconv"
	"strings"

	"github.com/yuin/goldmark"
	"github.com/yuin/goldmark/ast"
	"github.com/yuin/goldmark/extension"
	table "github.com/yuin/goldmark/extension/ast"
	"github.com/yuin/goldmark/text"
	"github.com/yuin/goldmark/util"
)

var (
	// Match quoted attributes as a unit so internal IDs never survive a citation with a > in its title.
	citationTag   = regexp.MustCompile(`(?i)</?(?:kb|web|ref)\b(?:"[^"]*(?:"|$)|'[^']*(?:'|$)|[^>"'])*(?:>|$)|(?i)<(?:k|w|we|r|re)$`)
	replyMarkdown = goldmark.New(goldmark.WithExtensions(extension.Table, extension.Strikethrough))
)

// formatWechatReply removes citation metadata and renders Markdown as readable chat text.
func formatWechatReply(answer string) string {
	source := []byte(citationTag.ReplaceAllString(answer, ""))
	document := replyMarkdown.Parser().Parse(text.NewReader(source))
	return strings.TrimSpace(wechatBlock(document, source))
}

// wechatBlock retains readable line breaks, list markers and table columns in plain text.
func wechatBlock(node ast.Node, source []byte) string {
	switch node.Kind() {
	case ast.KindParagraph, ast.KindTextBlock, ast.KindHeading, table.KindTableCell:
		return wechatInline(node, source)
	case ast.KindCodeBlock, ast.KindFencedCodeBlock:
		return strings.TrimRight(string(node.Lines().Value(source)), "\r\n")
	case ast.KindThematicBreak:
		return ""
	}
	separator := "\n\n"
	list, isList := node.(*ast.List)
	switch node.Kind() {
	case ast.KindList, table.KindTable:
		separator = "\n"
	case table.KindTableHeader, table.KindTableRow:
		separator = " ｜ "
	}
	var parts []string
	for child := node.FirstChild(); child != nil; child = child.NextSibling() {
		part := wechatBlock(child, source)
		if part == "" && child.Kind() != table.KindTableCell {
			continue
		}
		if isList {
			marker := "• "
			if list.IsOrdered() {
				marker = strconv.Itoa(list.Start+len(parts)) + ". "
			}
			part = marker + strings.ReplaceAll(part, "\n", "\n  ")
		}
		parts = append(parts, part)
	}
	return strings.Join(parts, separator)
}

// wechatInline writes the visible text of inline Markdown nodes and retains web link destinations.
func wechatInline(node ast.Node, source []byte) string {
	var output strings.Builder
	linkStart := 0
	_ = ast.Walk(node, func(node ast.Node, entering bool) (ast.WalkStatus, error) {
		switch node := node.(type) {
		case *ast.Text:
			if entering {
				value := node.Value(source)
				if node.IsRaw() || node.Parent().Kind() == ast.KindCodeSpan {
					output.WriteString(strings.ReplaceAll(string(value), "\n", " "))
				} else {
					output.Write(util.ResolveEntityNames(util.ResolveNumericReferences(util.UnescapePunctuations(value))))
				}
				if node.SoftLineBreak() || node.HardLineBreak() {
					output.WriteByte('\n')
				}
			}
		case *ast.String:
			if entering {
				output.Write(node.Value)
			}
		case *ast.AutoLink:
			if entering {
				output.Write(node.Label(source))
			}
		case *ast.Link:
			if entering {
				linkStart = output.Len()
			} else if url := string(node.Destination); (strings.HasPrefix(url, "https://") || strings.HasPrefix(url, "http://")) && output.String()[linkStart:] != url {
				output.WriteString("（" + url + "）")
			}
		}
		return ast.WalkContinue, nil
	})
	return strings.TrimSpace(output.String())
}
