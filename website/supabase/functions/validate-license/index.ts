import { serve as serveHttp } from "https://deno.land/std@0.177.0/http/server.ts";
import { withCors } from "../_shared/cors.ts";
import { normalizeSeatMode } from "../_shared/seat-mode.ts";
const serve = (handler: (req: Request) => Response | Promise<Response>) => serveHttp(withCors(handler));
import { createClient } from "https://esm.sh/@supabase/supabase-js@2.39.3";

// Default matches the production origin the marketing site actually serves
// from. MUST stay in sync with register-community-license/index.ts — if
// ALLOWED_ORIGIN is ever unset or misconfigured on only one function, the
// same browser session would see divergent CORS responses from the two
// license endpoints and one side of the register → validate flow would
// fail. Override via the ALLOWED_ORIGIN function secret for staging /
// preview envs.
const ALLOWED_ORIGIN = Deno.env.get("ALLOWED_ORIGIN") ?? "https://www.aidotnet.dev";

const corsHeaders = {
  "Access-Control-Allow-Origin": ALLOWED_ORIGIN,
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

interface ValidateRequest {
  license_key: string;
  machine_id_hash: string;
  hostname?: string;
  os_description?: string;
  // Issue #1195: optional analytics tag identifying which client package
  // made this validation call (e.g., "AiDotNet", "AiDotNet.Tensors").
  // The server does NOT gate on this field — it always returns the full
  // capability set the user's tier authorises, and each package locally
  // verifies the specific capability it cares about. Passing `package`
  // is purely a hint so dashboards can break validation traffic down by
  // SDK origin. Omitted by clients on older SDK versions; we accept that
  // and just don't tag those rows.
  package?: string;
  // "ephemeral" (CI job / throwaway container: a short seat lease) or "persistent" (default). See _shared/seat-mode.ts.
  seat_mode?: string;
}

serve(async (req: Request) => {
  // Handle CORS preflight
  if (req.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: corsHeaders });
  }

  if (req.method !== "POST") {
    return new Response(
      JSON.stringify({ valid: false, error: "method_not_allowed" }),
      { status: 405, headers: { ...corsHeaders, "Content-Type": "application/json" } }
    );
  }

  try {
    const body: ValidateRequest = await req.json();

    if (!body.license_key || !body.machine_id_hash) {
      return new Response(
        JSON.stringify({
          valid: false,
          error: "missing_fields",
          message: "license_key and machine_id_hash are required.",
        }),
        { status: 400, headers: { ...corsHeaders, "Content-Type": "application/json" } }
      );
    }

    // Create Supabase client with service role key for RPC access
    const supabaseUrl = Deno.env.get("SUPABASE_URL");
    const supabaseServiceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY");

    if (!supabaseUrl || !supabaseServiceKey) {
      console.error("Missing required environment variables: SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY");
      return new Response(
        JSON.stringify({ valid: false, error: "server_configuration_error" }),
        { status: 500, headers: { ...corsHeaders, "Content-Type": "application/json" } }
      );
    }

    const supabase = createClient(supabaseUrl, supabaseServiceKey);

    // Call the validate_license_key database function. `package` is an
    // analytics hint introduced by issue #1195; the RPC stores it on the
    // activation row. Older clients that don't send the field pass null,
    // which the SQL function treats as "no package tag" and leaves the
    // existing value untouched.
    const { data, error } = await supabase.rpc("validate_license_key", {
      p_license_key: body.license_key,
      p_machine_id_hash: body.machine_id_hash,
      p_hostname: body.hostname ?? null,
      p_os_description: body.os_description ?? null,
      p_package: body.package ?? null,
      p_seat_mode: normalizeSeatMode(body.seat_mode),
    });

    if (error) {
      console.error("RPC error:", error);
      return new Response(
        JSON.stringify({
          valid: false,
          error: "server_error",
          message: "License validation failed. Please try again.",
        }),
        { status: 500, headers: { ...corsHeaders, "Content-Type": "application/json" } }
      );
    }

    const result = data as Record<string, unknown>;
    const httpStatus = result.valid ? 200 : 403;

    return new Response(JSON.stringify(result), {
      status: httpStatus,
      headers: { ...corsHeaders, "Content-Type": "application/json" },
    });
  } catch (err) {
    console.error("Unexpected error:", err);
    return new Response(
      JSON.stringify({
        valid: false,
        error: "server_error",
        message: "An unexpected error occurred.",
      }),
      { status: 500, headers: { ...corsHeaders, "Content-Type": "application/json" } }
    );
  }
});
