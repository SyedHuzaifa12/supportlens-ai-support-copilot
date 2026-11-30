export function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
      <circle cx="16" cy="16" r="13.5" fill="none" stroke="currentColor" strokeWidth="1.6" opacity=".28" />
      <path
        d="M16 1.8v4.4M30.2 16h-4.4M16 30.2v-4.4M1.8 16h4.4"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        opacity=".5"
      />
      <circle cx="16" cy="16" r="8.2" fill="none" stroke="var(--accent)" strokeWidth="2.2" />
      <circle cx="18.4" cy="13.6" r="2.6" fill="var(--accent)" />
    </svg>
  );
}
