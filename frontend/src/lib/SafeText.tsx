/**
 * Safe rendering of model-generated text. The only formatting honoured is `inline code` (backticks) and line
 * breaks; everything else is rendered as plain text by React (no HTML, no links, no Markdown parser, no
 * dangerouslySetInnerHTML). Model output is never treated as markup.
 */
import { Fragment } from 'react';

export function SafeText({ text, className }: { text: string; className?: string }) {
  const parts = text.split('`');
  // An unmatched backtick leaves an odd number of separators: render it literally.
  const balanced = parts.length % 2 === 1;
  return (
    <span className={className}>
      {parts.map((part, i) =>
        balanced && i % 2 === 1 ? (
          <code key={i}>{part}</code>
        ) : (
          <Fragment key={i}>{balanced ? part : i === 0 ? part : `\`${part}`}</Fragment>
        ),
      )}
    </span>
  );
}

/** Paragraphs separated by blank lines, each rendered with SafeText. */
export function SafeParagraphs({ text }: { text: string }) {
  const paras = text
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean);
  return (
    <>
      {paras.map((p, i) => (
        <p key={i}>
          <SafeText text={p} />
        </p>
      ))}
    </>
  );
}
