import { ActivePill } from "./ui/active-pill";

interface ChoiceProps<Value extends string> {
  name: string;
  legend: string;
  options: Partial<Record<Value, string>>;
  value: Value;
  onChange: (value: Value) => void;
  disabled?: Value[];
}

/** A native radio group drawn as a segmented control: one tab stop, arrow keys move the selection. */
export function Choice<Value extends string>({ name, legend, options, value, onChange, disabled = [] }: ChoiceProps<Value>) {
  return (
    <fieldset className="segmented">
      <legend>{legend}</legend>
      {(Object.entries(options) as [Value, string][]).map(([option, text]) => (
        <label key={option}>
          {option === value && <ActivePill group={name} />}
          <input type="radio" name={name} value={option} checked={option === value} disabled={disabled.includes(option)} onChange={() => onChange(option)} />
          <span>{text}</span>
        </label>
      ))}
    </fieldset>
  );
}
