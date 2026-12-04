=== keyof-typeof
ask: What does keyof typeof mean in TypeScript?
ask: get a type from an object in typescript
--- answer
`typeof` (in a type position) gets the type of a value, and `keyof` gets the union of a type's keys. Together, they turn an object you already have into a type of its keys:

```typescript
const colors = {
  primary: "#0066ff",
  danger: "#e5484d",
  muted: "#8b8d98",
};

type Colors = typeof colors;
type ColorName = keyof typeof colors;

function colorFor(name: ColorName): string {
  return colors[name];
}

const button = colorFor("danger");
```

`Colors` is `{ primary: string; danger: string; muted: string }` and `ColorName` is `"primary" | "danger" | "muted"`. The object stays the single source of truth: add a color to it, and `ColorName` updates on its own. Calling `colorFor("blue")` is a compile error.

To get the values as literal types too, add `as const` to the object; then `(typeof colors)[ColorName]` is `"#0066ff" | "#e5484d" | "#8b8d98"` instead of `string`.
--- test
assert.equal(button, "#e5484d");
// @ts-expect-error: "blue" is not a ColorName
colorFor("blue");

=== utility-pick-omit
ask: How do Pick and Omit work in TypeScript?
ask: create a type with only some properties of another type
--- answer
`Pick` builds a type from chosen properties of another type, and `Omit` from all properties except the ones you list:

```typescript
interface User {
  id: number;
  name: string;
  email: string;
  passwordHash: string;
  createdAt: Date;
}

type PublicUser = Omit<User, "passwordHash" | "email">;
type UserPreview = Pick<User, "id" | "name">;
type NewUser = Omit<User, "id" | "createdAt">;

function toPublic(user: User): PublicUser {
  const { passwordHash, email, ...rest } = user;
  return rest;
}

const ana: User = { id: 1, name: "Ana", email: "ana@example.com", passwordHash: "x", createdAt: new Date(0) };
const shown = toPublic(ana);
const preview: UserPreview = { id: ana.id, name: ana.name };
```

Deriving types this way keeps them in sync: add a field to `User`, and `PublicUser` gets it automatically. Note that types don't remove data at runtime, which is why `toPublic` actually strips the fields with destructuring; a `User` object passed where a `PublicUser` is expected would still carry its password hash.
--- test
assert.deepEqual(Object.keys(shown), ["id", "name", "createdAt"]);
assert.deepEqual(preview, { id: 1, name: "Ana" });
// @ts-expect-error: PublicUser has no passwordHash
shown.passwordHash;
