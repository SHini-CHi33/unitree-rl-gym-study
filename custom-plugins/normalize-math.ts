
import type { QuartzTransformerPlugin } from "../plugins/types"

type Range = {
  start: number
  end: number
}

function isEscaped(text: string, index: number): boolean {
  let count = 0
  for (let i = index - 1; i >= 0 && text[i] === "\\"; i--) {
    count++
  }
  return count % 2 === 1
}

function getInlineCodeRanges(line: string): Range[] {
  const ranges: Range[] = []

  for (let i = 0; i < line.length;) {
    if (line[i] !== "`" || isEscaped(line, i)) {
      i++
      continue
    }

    let runLength = 1
    while (line[i + runLength] === "`") runLength++

    let cursor = i + runLength
    let close = -1

    while (cursor < line.length) {
      const next = line.indexOf("`", cursor)
      if (next === -1) break

      let nextRun = 1
      while (line[next + nextRun] === "`") nextRun++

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
// HTML 预处理
// 解决 Day13 中 div 容器内部的空白行问题
// --------------------------------------------------

function removeBlankLinesInsideDivs(src: string): string {
  const lines = src.split(/\r?\n/)
  const output: string[] = []

  let inFrontMatter = lines[0]?.trim() === "---"
  let fenceChar: string | null = null
  let fenceLength = 0
  let divDepth = 0
  let inHtmlComment = false

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]

    // 保留 YAML Frontmatter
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

    // 在普通 Markdown 区域保护代码围栏
    if (divDepth === 0 && fenceChar !== null) {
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

    if (divDepth === 0) {
      const opening = line.match(/^ {0,3}(`{3,}|~{3,})/)

      if (opening) {
        fenceChar = opening[1][0]
        fenceLength = opening[1].length
        output.push(line)
        continue
      }
    }

    // HTML div 内部的空行会终止 CommonMark HTML Block
    if (divDepth > 0 && line.trim() === "") {
      continue
    }

    output.push(line)

    const inlineCodeRanges = getInlineCodeRanges(line)
    let cursor = 0

    while (cursor < line.length) {
      // 处理多行 HTML 注释
      if (inHtmlComment) {
        const commentEnd = line.indexOf("-->", cursor)

        if (commentEnd === -1) break

        inHtmlComment = false
        cursor = commentEnd + 3
        continue
      }

      const tagStart = line.indexOf("<", cursor)
      if (tagStart === -1) break

      // 忽略行内代码中的 HTML 字符串
      if (isInsideCode(tagStart, inlineCodeRanges)) {
        cursor = tagStart + 1
        continue
      }

      // 跳过 HTML 注释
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
      const isClosing = /^<\s*\//.test(tag)
      const isSelfClosing = /\/\s*>$/.test(tag)

      if (isClosing) {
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
    while (line[i + runLength] === "$") runLength++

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
    while (line[i + runLength] === "$") runLength++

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

function looksLikeMath(value: string): boolean {
  return (
    /\\[A-Za-z]+/.test(value) ||
    /^\s*(?:=|[A-Za-z][\w.\\{}^]*\s*=|\(|\[)/.test(value)
  )
}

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

function normalizeMathSource(src: string): string {
  // 先处理 HTML 容器，再处理数学公式
  const normalizedHtml = removeBlankLinesInsideDivs(src)

  const lines = normalizedHtml.split(/\r?\n/)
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

    // 不改动 HTML 和 SVG 标签行
    if (/<\/?[A-Za-z][^>]*>/.test(line)) {
      output.push(line)
      continue
    }

    const ranges = getInlineCodeRanges(line)
    const trimmed = line.trim()

    const fourDollarPosition = findFourDollars(line, ranges)

    if (inMath && fourDollarPosition !== -1) {
      const before = line.slice(0, fourDollarPosition).trimEnd()
      const after = line.slice(fourDollarPosition + 4).trimStart()

      output.push(before, "$$", "", "$$", after)
      continue
    }

    const positions = getDoubleDollarPositions(line, ranges)

    if (trimmed === "$$" && positions.length === 1) {
      output.push(line)
      inMath = !inMath
      continue
    }

    if (trimmed === "$$$$" && inMath) {
      output.push("$$", "", "$$")
      continue
    }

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

    if (positions.length === 1) {
      const position = positions[0]
      const before = line.slice(0, position)
      const after = line.slice(position + 2)

      if (!inMath) {
        if (!before.trim() && after.trim()) {
          output.push("$$", after)
          inMath = true
          continue
        }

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
        if (before.trim() && !after.trim()) {
          output.push(before.trimEnd(), "$$")
          inMath = false
          continue
        }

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
