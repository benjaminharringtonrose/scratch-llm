/**
 * The calculator Scratch calls for arithmetic; trainer/calculator.py is the
 * Python copy, and `npm run check` compares the two.
 *
 * The model writes an expression between << and >>, like "Add them:
 * <<156 + 289>>". When it writes >>, generateReply evaluates the expression
 * and puts " = 445" into the reply, and the model goes on from there. The
 * markers stay in the stored reply (the model reads its earlier replies the
 * way it was trained) and are hidden on screen by displayText.
 */

const OPEN = '<<';
const CLOSE = '>>';
const FENCE = '```';
const ARITHMETIC = /^[\d\s.,+\-×x*÷/()]+$/;
const TOKEN = /\s*(\d+(?:\.\d+)?|[-+×x*÷/()])/y;
const LIMIT = 1e15;

class Parser {
  private tokens: string[] = [];
  private index = 0;

  constructor(text: string) {
    let position = 0;
    while (position < text.length) {
      TOKEN.lastIndex = position;
      const match = TOKEN.exec(text);
      if (!match) {
        if (text.slice(position).trim()) throw new Error(text);
        break;
      }
      this.tokens.push(match[1]);
      position = TOKEN.lastIndex;
    }
  }

  peek(): string | undefined {
    return this.tokens[this.index];
  }

  private take(): string {
    const token = this.peek();
    if (token === undefined) throw new Error('end');
    this.index += 1;
    return token;
  }

  expression(): number {
    let value = this.term();
    while (this.peek() === '+' || this.peek() === '-') {
      value = this.take() === '+' ? value + this.term() : value - this.term();
    }
    return value;
  }

  private term(): number {
    let value = this.factor();
    for (let op = this.peek(); op !== undefined && '×x*÷/'.includes(op); op = this.peek()) {
      this.take();
      const right = this.factor();
      if (op === '÷' || op === '/') {
        if (right === 0) throw new Error('division by zero');
        value = value / right;
      } else value = value * right;
    }
    return value;
  }

  private factor(): number {
    const token = this.take();
    if (token === '-') return -this.factor();
    if (token === '(') {
      const value = this.expression();
      if (this.take() !== ')') throw new Error(')');
      return value;
    }
    if (/^\d/.test(token)) return parseFloat(token);
    throw new Error(token);
  }
}

/** The value of an arithmetic expression as text, or null. */
export function evaluate(expression: string): string | null {
  const text = expression.replace(/(\d),(?=\d{3}\b)/g, '$1');
  if (!ARITHMETIC.test(text) || !/\d/.test(text)) return null;
  let value: number;
  try {
    const parser = new Parser(text);
    value = parser.expression();
    if (parser.peek() !== undefined) return null;
  } catch {
    return null;
  }
  if (!Number.isFinite(value) || Math.abs(value) >= LIMIT) return null;
  const rounded = Math.sign(value) * (Math.floor(Math.abs(value) * 1e4 + 0.5) / 1e4);
  return Number.isInteger(rounded) ? String(Math.trunc(rounded)) : String(rounded);
}

function outsideCode(text: string): boolean {
  return text.split(FENCE).length % 2 === 1;
}

/** The expression of a call the text has just closed with >>, outside code blocks, or null. */
export function findCall(text: string): string | null {
  if (!text.endsWith(CLOSE) || !outsideCode(text)) return null;
  const start = text.lastIndexOf(OPEN, text.length - CLOSE.length - 1);
  if (start < 0) return null;
  const inner = text.slice(start + OPEN.length, -CLOSE.length);
  // Calls are written "<<156 + 289>>"; a space after << is code ("a << 2 >> 1") or prose.
  if (inner.includes(CLOSE) || !ARITHMETIC.test(inner) || /^\s/.test(inner)) return null;
  return inner;
}

/** What to insert after text, when text has just closed a calculator call. */
export function callResult(text: string): string | null {
  const expression = findCall(text);
  const value = expression === null ? null : evaluate(expression);
  return value === null ? null : ` = ${value}`;
}

const CALL = /<<([^<>\s][^<>\n]*?)>>/g;
const OPEN_CALL = /<<([^<>\s][^<>\n]*)$|<<$/;

/** The reply as shown: calculator markers removed outside code blocks, so "<<5 + 3>> = 8" reads "5 + 3 = 8". */
export function displayText(text: string): string {
  if (!text.includes(OPEN)) return text;
  return text
    .split(FENCE)
    .map((part, index) => {
      if (index % 2 === 1) return part;
      const closed = part.replace(CALL, (whole, inner: string) => (ARITHMETIC.test(inner) ? inner : whole));
      return closed.replace(OPEN_CALL, (whole, inner?: string) =>
        inner === undefined || ARITHMETIC.test(inner) ? (inner ?? '') : whole,
      );
    })
    .join(FENCE);
}
