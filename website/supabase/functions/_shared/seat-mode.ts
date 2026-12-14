// Seat mode of a license validation: "ephemeral" for a CI job or throwaway container, whose seat is a short lease
// (license_keys.ephemeral_activation_lease, 2 hours by default) that frees itself soon after the container exits;
// "persistent" for a workstation or server, which keeps the key's full activation_lease (7 days). The SDK sends it as
// `seat_mode` (LicenseSeatIdentity); older SDKs omit it and get the persistent default.
// See migration 20261213000000_license_ephemeral_seat_lease.sql.
export type SeatMode = "ephemeral" | "persistent";

/** Only the two known values are forwarded to validate_license_key; anything else is null (the default). */
export function normalizeSeatMode(value: unknown): SeatMode | null {
  if (typeof value !== "string") return null;
  const v = value.trim().toLowerCase();
  return v === "ephemeral" || v === "persistent" ? v : null;
}
