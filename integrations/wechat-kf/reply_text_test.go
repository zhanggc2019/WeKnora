package main

import "testing"

// TestFormatWechatReply checks that formatting keeps the content customers read and removes internal metadata.
func TestFormatWechatReply(t *testing.T) {
	tests := []struct{ name, input, want string }{
		{
			"table and links",
			"| **指标** | 数值 |\n| --- | --- |\n| 网民 | 11.08 亿<kb doc=\"A > B.pdf\" chunk_id=\"internal\" /> |\n\n[官网](https://example.com) <web url=\"https://example.com\" />",
			"指标 ｜ 数值\n网民 ｜ 11.08 亿\n\n官网（https://example.com）",
		},
		{
			"ordered list and literal symbols",
			"3. **增长** 1.3%，对应 `a_b`\n4. *总计* 2 × 3 = 6，A &amp; B",
			"3. 增长 1.3%，对应 a_b\n4. 总计 2 × 3 = 6，A & B",
		},
		{"incomplete citation", `共计 42 人。<kb doc="A > B.pdf" chunk_id="`, "共计 42 人。"},
		{"unfinished tag name", `共计 42 人。<k`, "共计 42 人。"},
		{"citations alone", `<ref url="chunk://1"/> <kb doc="内部记录.pdf" />`, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := formatWechatReply(tt.input); got != tt.want {
				t.Fatalf("formatted reply = %q, want %q", got, tt.want)
			}
		})
	}
}
