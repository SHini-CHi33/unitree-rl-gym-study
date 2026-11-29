
import type { QuartzTransformerPlugin } from "../plugins/types"

type Range = {
  start: number
  end: number
}

// 判断当前位置是否被反斜杠转义
function isEscaped(text: string, index: number): boolean {
  let count = 0
  for (let i = index - 1; i >= 0 && text[i] === "\\"; i--) {
    count++
  }
  return count % 2 === 1
}

// 找出行内代码区域，避免处理代码中的 $$
function getInlineCodeRanges(line: string): Range[] {
  const ranges: Range[] = []

  for (let i = 0; i < line.length;) {
    if (line[i] !== "`" || isEscaped(line, i)) {
      i++
      continue
    }

    let runLength = 1
    while (line[i + runLength] === "`") {
      runLength++
    }

    let cursor = i + runLength
    let close = -1

    while (cursor < line.length) {
      const next = line.indexOf("`", cursor)
      if (next === -1) break

      let nextRun = 1
      while (line[next + nextRun] === "`") {
        nextRun++
      }

      if (nextRun === runLength) {
        close = next + nextRun
        break
      }

      cursor = next + nextRun
    }

    if (close !== -1) {
      ranges.push({ start: i, end: close })
      i = close
    } else {
      i += runLength
    }
  }

  return ranges
}

function isInsideCode(index: number, ranges: Range[]): boolean {
  return ranges.some(
    (range) => index >= range.start && index < range.end,
  )
}

// --------------------------------------------------
// HTML 预处理：移除 div 容器内部的空白行
// --------------------------------------------------

function removeBlankLinesInsideDivs(src: string): string {
  const lines = src.split(/\r?\n/)
  const output: string[] = []

  let inFrontMatter = lines[0]?.trim() === "---"
  let fenceChar: string | null = null
  let fenceLength = 0

  // 当前嵌套的 div 数量
  let divDepth = 0

  // 是否处于 HTML 注释中
  let inHtmlComment = false

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]

    // 保护 YAML Frontmatter
    if (i === 0 && inFrontMatter) {
      output.push(line)
      continue
    }

    if (inFrontMatter) {
      output.push(line)

      if (line.trim() === "---" || line.trim() === "...") {
        inFrontMatter = false
      }

      continue
    }

    // 只有不在 HTML div 内时，才识别 Markdown 代码围栏
    if (divDepth === 0) {
      // 保护代码围栏内部的空白行
      if (fenceChar !== null) {
        output.push(line)

        const closing = line.match(/^ {0,3}(`{3,}|~{3,})\s*$/)

        if (
          closing &&
          closing[1][0] === fenceChar &&
          closing[1].length >= fenceLength
        ) {
          fenceChar = null
          fenceLength = 0
        }

        continue
      }

      // 检查代码围栏开始
      const opening = line.match(/^ {0,3}(`{3,}|~{3,})/)

      if (opening) {
        fenceChar = opening[1][0]
        fenceLength = opening[1].length
        output.push(line)
        continue
      }
    }

    // HTML 容器内部的空白行会让 CommonMark 结束 HTML Block
    // 因此只在 div 内删除纯空白行
    if (divDepth > 0 && line.trim() === "") {
      continue
    }

    output.push(line)

    // 在 div 外部保护行内代码中的 <div>
    const inlineCodeRanges =
      divDepth === 0 ? getInlineCodeRanges(line) : []

    // 扫描当前行中的 div 标签和 HTML 注释
    let cursor = 0

    while (cursor < line.length) {
      // 如果之前进入了多行 HTML 注释
      if (inHtmlComment) {
        const commentEnd = line.indexOf("-->", cursor)

        if (commentEnd === -1) {
          break
        }

        inHtmlComment = false
        cursor = commentEnd + 3
        continue
      }

      const tagStart = line.indexOf("<", cursor)

      if (tagStart === -1) {
        break
      }

      // 忽略行内代码中的 HTML
      if (isInsideCode(tagStart, inlineCodeRanges)) {
        cursor = tagStart + 1
        continue
      }

      // 处理 HTML 注释
      if (line.startsWith("<!--", tagStart)) {
        inHtmlComment = true
        cursor = tagStart + 4
        continue
      }

      // 只追踪 div 标签
      const match = line
        .slice(tagStart)
        .match(/^<\/?\s*div\b[^>]*>/i)

      if (!match) {
        cursor = tagStart + 1
        continue
      }

      const tag = match[0]
      const isClosingTag = /^<\s*\//.test(tag)
      const isSelfClosing = /\/\s*>$/.test(tag)

      if (isClosingTag) {
        divDepth = Math.max(0, divDepth - 1)
      } else if (!isSelfClosing) {
        divDepth++
      }

      cursor = tagStart + tag.length
    }
  }

  return output.join("\n")
}

// --------------------------------------------------
// 数学公式预处理
// --------------------------------------------------

// 找出未转义、且不在行内代码中的 $$
function getDoubleDollarPositions(
  line: string,
  ranges: Range[],
): number[] {
  const positions: number[] = []

  for (let i = 0; i < line.length;) {
    if (line[i] !== "$") {
      i++
      continue
    }

    let runLength = 1
    while (line[i + runLength] === "$") {
      runLength++
    }

    if (
      runLength === 2 &&
      !isEscaped(line, i) &&
      !isInsideCode(i, ranges)
    ) {
      positions.push(i)
    }

    i += runLength
  }

  return positions
}

// 查找数学块内部连续的四个美元符号
function findFourDollars(
  line: string,
  ranges: Range[],
): number {
  for (let i = 0; i < line.length;) {
    if (line[i] !== "$") {
      i++
      continue
    }

    let runLength = 1
    while (line[i + runLength] === "$") {
      runLength++
    }

    if (
      runLength === 4 &&
      !isEscaped(line, i) &&
      !isInsideCode(i, ranges)
    ) {
      return i
    }

    i += runLength
  }

  return -1
}

// 判断一行是否明显是数学表达式
function looksLikeMath(value: string): boolean {
  return (
    /\\[A-Za-z]+/.test(value) ||
    /^\s*(?:=|[A-Za-z][\w.\\{}^]*\s*=|\(|\[)/.test(value)
  )
}

// 将同一行中完整的 $$公式$$ 转换成 $公式$
function replacePairsWithInlineMath(
  line: string,
  positions: number[],
): string {
  let result = ""
  let cursor = 0

  for (let i = 0; i < positions.length; i += 2) {
    const open = positions[i]
    const close = positions[i + 1]

    result += line.slice(cursor, open) + "$"
    result += line.slice(open + 2, close) + "$"

    cursor = close + 2
  }

  return result + line.slice(cursor)
}

// 全站 Markdown 预处理
function normalizeMathSource(src: string): string {
  // 先修复 HTML 容器内部的空白行
  const htmlNormalized = removeBlankLinesInsideDivs(src)

  const lines = htmlNormalized.split(/\r?\n/)
  const output: string[] = []

  let inMath = false
  let inFrontMatter = lines[0]?.trim() === "---"
  let fenceChar: string | null = null
  let fenceLength = 0

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]

    // 保护 YAML Frontmatter
    if (i === 0 && inFrontMatter) {
      output.push(line)
      continue
    }

    if (inFrontMatter) {
      output.push(line)

      if (line.trim() === "---" || line.trim() === "...") {
        inFrontMatter = false
      }

      continue
    }

    // 保护 Markdown 代码围栏
    if (fenceChar !== null) {
      output.push(line)

      const closing = line.match(/^ {0,3}(`{3,}|~{3,})\s*$/)

      if (
        closing &&
        closing[1][0] === fenceChar &&
        closing[1].length >= fenceLength
      ) {
        fenceChar = null
        fenceLength = 0
      }

      continue
    }

    const opening = line.match(/^ {0,3}(`{3,}|~{3,})/)

    if (opening) {
      fenceChar = opening[1][0]
      fenceLength = opening[1].length
      output.push(line)
      continue
    }

    // 暂不改动 HTML 和 SVG 标签所在的行
    if (/<\/?[A-Za-z][^>]*>/.test(line)) {
      output.push(line)
      continue
    }

    const ranges = getInlineCodeRanges(line)
    const trimmed = line.trim()

    // 数学块内部出现四个连续的 $
    const fourDollarPosition = findFourDollars(line, ranges)

    if (inMath && fourDollarPosition !== -1) {
      const before = line.slice(0, fourDollarPosition).trimEnd()
      const after = line.slice(fourDollarPosition + 4).trimStart()

      output.push(before, "$$", "", "$$", after)
      continue
    }

    const positions = getDoubleDollarPositions(line, ranges)

    // 独立的 $$：打开或关闭数学块
    if (trimmed === "$$" && positions.length === 1) {
      output.push(line)
      inMath = !inMath
      continue
    }

    // 数学块中，单独一行的 $$$$
    if (trimmed === "$$$$" && inMath) {
      output.push("$$", "", "$$")
      continue
    }

    // 同一行中出现完整的 $$公式$$
    if (
      !inMath &&
      positions.length >= 2 &&
      positions.length % 2 === 0
    ) {
      if (
        positions.length === 2 &&
        line.slice(0, positions[0]).trim() === "" &&
        line.slice(positions[1] + 2).trim() === ""
      ) {
        const formula = line
          .slice(positions[0] + 2, positions[1])
          .trim()

        output.push("", "$$", formula, "$$", "")
      } else {
        output.push(replacePairsWithInlineMath(line, positions))
      }

      continue
    }

    // 处理与公式内容黏在一起的开头或结尾 $$
    if (positions.length === 1) {
      const position = positions[0]
      const before = line.slice(0, position)
      const after = line.slice(position + 2)

      if (!inMath) {
        // $$黏在公式开头
        if (!before.trim() && after.trim()) {
          output.push("$$", after)
          inMath = true
          continue
        }

        // $$黏在公式结尾
        if (before.trim() && !after.trim()) {
          const expression = before.trim()

          if (looksLikeMath(expression)) {
            output.push("", "$$", expression, "$$", "")
          } else {
            output.push(before.trimEnd(), "", "$$")
            inMath = true
          }

          continue
        }
      } else {
        // 数学块中的公式内容与结束符黏在一起
        if (before.trim() && !after.trim()) {
          output.push(before.trimEnd(), "$$")
          inMath = false
          continue
        }

        // 数学块结束符黏在下一段内容前
        if (!before.trim() && after.trim()) {
          output.push("$$", "", after)
          inMath = false
          continue
        }
      }
    }

    output.push(line)
  }

  return output.join("\n")
}

export const NormalizeMath: QuartzTransformerPlugin = () => ({
  name: "NormalizeMath",

  textTransform(_ctx, src) {
    return normalizeMathSource(src)
  },
})
