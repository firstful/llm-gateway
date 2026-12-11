using System.Text.Json.Nodes;
using LlmGateway;

var builder = WebApplication.CreateBuilder(args);
builder.Logging.SetMinimumLevel(LogLevel.Warning);
builder.Services.AddHostedService<LiveFlusherService>();
builder.Services.AddHostedService<StatsFlusherService>();
builder.Services.AddHostedService<ModelScorerService>();
builder.Services.AddHostedService<SessionPrunerService>();

// PORT env parity with the Python version (ASPNETCORE_URLS wins if set)
var port = Environment.GetEnvironmentVariable("PORT");
if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("ASPNETCORE_URLS")))
{
    builder.WebHost.UseUrls($"http://+:{port ?? "8080"}");
}

// Disable Kestrel's minimum request-body data rate. The default (240 bytes/s)
// aborts slow/large request bodies (e.g. Hermes cron prompts ~20KB) with
// "Reading the request body timed out due to data arriving too slowly", which
// ParseBody turns into a 400 "request body must be JSON". See MinRequestBodyDataRate.
builder.WebHost.ConfigureKestrel(o =>
{
    o.Limits.MinRequestBodyDataRate = null;
    o.Limits.MinResponseDataRate = null;
});

var app = builder.Build();

// ---------------- error handling ----------------
app.Use(async (ctx, next) =>
{
    try { await next(); }
    catch (ApiError e)
    {
        ctx.Response.StatusCode = e.Status;
        ctx.Response.ContentType = "application/json";
        var body = new JsonObject
        {
            ["error"] = new JsonObject
            {
                ["message"] = e.Message,
                ["type"] = "invalid_request_error",
                ["code"] = null,
            },
        };
        await ctx.Response.WriteAsync(body.ToJsonString());
    }
});

Sessions.Init();
MetricsStore.Load();
ModelPin.Load();
var uiPath = Path.Combine(AppContext.BaseDirectory, "ui.html");
var statusPath = Path.Combine(AppContext.BaseDirectory, "status.html");
var rankingPath = Path.Combine(AppContext.BaseDirectory, "ranking.html");
var indexPath = Path.Combine(AppContext.BaseDirectory, "index.html");

// ---------------- landing page (root) ----------------
app.MapGet("/", () => Results.File(indexPath, "text/html"));
// ---------------- chat UI (canonical /chat, /ui kept as legacy alias) -------
app.MapGet("/chat", () => Results.File(uiPath, "text/html"));
app.MapGet("/ui", () => Results.File(uiPath, "text/html"));
// ---------------- model ranking ----------------
app.MapGet("/ranking", (HttpContext ctx) =>
{
    ctx.Response.Headers["Cache-Control"] = "no-store, no-cache, must-revalidate";
    return Results.File(rankingPath, "text/html");
});
app.MapGet("/status", () => Results.File(statusPath, "text/html"));

// ---------------- health ----------------
app.MapGet("/health", () => new JsonObject
{
    ["status"] = "ok",
    ["app"] = Env.AppName,
    ["providers"] = new JsonArray(Providers.All.Select(p => (JsonNode)p.Key).ToArray()),
    ["rag"] = new JsonObject { ["enabled"] = Env.RagEnabled, ["base_url"] = Env.RagBaseUrl },
    ["live_ingest"] = new JsonObject { ["enabled"] = Env.LiveIngestEnabled, ["queued"] = Rag.LiveQueue.Reader.Count },
    ["pin"] = ModelPin.Describe(),
});

// ---------------- request statistics ----------------
app.MapGet("/stats", (int limit = 20) => Results.Json(Stats.GetStats(limit)));

// ---------------- live local-LLM status (cached 5s) ----------------
var localStatus = new LocalStatusCache();
app.MapGet("/local/status", () => localStatus.Get());

// ---------------- provider availability for the UI status bar ----------------
app.MapGet("/local/providers", async () =>
{
    var outObj = new JsonObject();
    foreach (var p in Providers.All)
    {
        var served = await Providers.ProviderModelsAsync(p.Key);
        outObj[p.Key] = new JsonObject
        {
            ["label"] = p.Label,
            ["reachable"] = served is not null,
            ["models"] = served is null
                ? new JsonArray()
                : new JsonArray(served.OrderBy(x => x, StringComparer.Ordinal).Select(s => (JsonNode)s).ToArray()),
        };
    }
    return Results.Json(outObj);
});

// ---------------- provider status (JSON feed for /status) ----------------
app.MapGet("/status.json", async () =>
{
    var prov = new JsonObject();
    foreach (var p in Providers.All)
    {
        var pr = await Providers.ProbeAsync(p.Key);
        var models = p.Key == "local" ? null : await Providers.ProviderModelsAsync(p.Key);
        prov[p.Key] = new JsonObject
        {
            ["key"] = p.Key,
            ["label"] = p.Label,
            ["reachable"] = pr?.Reachable ?? false,
            ["latency_ms"] = pr?.LatencyMs ?? 0,
            ["model_count"] = pr?.ModelCount ?? 0,
            ["models"] = models is null
                ? new JsonArray()
                : new JsonArray(models.OrderBy(x => x, StringComparer.Ordinal).Select(s => (JsonNode)s).ToArray()),
        };
    }

    var recent = ReqLog.Recent(Env.ReqLogWindowSeconds);
    var provRec = new JsonObject();
    foreach (var (k, v) in recent.Providers.OrderBy(kv => kv.Key))
        provRec[k] = new JsonObject
        {
            ["ok"] = v.Ok,
            ["fail"] = v.Fail,
            ["last_error"] = ReqLog.Trunc(v.LastError),
            ["last_upstream"] = v.LastUpstream,
        };

    return Results.Json(new JsonObject
    {
        ["ts"] = DateTimeOffset.UtcNow.ToString("yyyy-MM-dd'T'HH:mm:ss'Z'"),
        ["app"] = Env.AppName,
        ["version"] = Env.AppVersion,
        ["providers"] = prov,
        ["scorer"] = new JsonObject
        {
            ["ready"] = ModelScorerService.Current.Length > 0,
            ["last_refresh"] = ModelScorerService.LastOk == DateTimeOffset.MinValue
                ? null : ModelScorerService.LastOk.ToString("yyyy-MM-dd'T'HH:mm:ss'Z'"),
            ["last_error"] = ModelScorerService.LastError == "" ? null : ModelScorerService.LastError,
            ["cost_weight"] = ModelScorerService.CostWeight,
            ["pin"] = ModelPin.Describe(),
            ["quota"] = ModelScorerService.Quota?["usage"]?.DeepClone(),
            ["paid_quota_blocked"] = ModelScorerService.PaidQuotaBlocked,
            ["metrics_half_life_h"] = Env.MetricsHalfLife.TotalHours,
            ["order"] = new JsonArray(ModelScorerService.Current.Select(m => (JsonNode)m!).ToArray()),
            ["models"] = ModelScorerService.Describe(),
        },
        ["recent"] = new JsonObject
        {
            ["window_s"] = Env.ReqLogWindowSeconds,
            ["requests"] = recent.Requests,
            ["errors"] = recent.Errors,
            ["providers"] = provRec,
        },
    });
});

// ---------------- operator model pin ----------------
// Swap the model `auto`/`free` resolves to, to A/B one against another without
// editing .env and restarting. Always TTL'd: a pin left on becomes the
// permanent configuration by accident, which is the failure this avoids.
app.MapGet("/admin/model", () => Results.Json(ModelPin.Describe()));

app.MapPost("/admin/model", async (HttpContext ctx) =>
{
    if (!AdminOk(ctx)) return Results.Json(AdminDenied(), statusCode: 503);

    JsonObject? body;
    try { body = await JsonNode.ParseAsync(ctx.Request.Body) as JsonObject; }
    catch (Exception e) { return Results.Json(new JsonObject { ["error"] = $"invalid JSON body: {e.Message}" }, statusCode: 400); }
    if (body is null) return Results.Json(new JsonObject { ["error"] = "a JSON body is required" }, statusCode: 400);

    var model = body["model"]?.GetValue<string>() ?? "";
    var fallback = body["fallback"]?.GetValue<bool>() ?? false;
    // 0 means "use the default"; negative or absurd values are clamped in Set.
    var ttl = body["ttl_s"] is { } t && t.GetValueKind() != System.Text.Json.JsonValueKind.Null
        ? t.GetValue<int>() : ModelPin.DefaultTtlSeconds;

    var (ok, message, state) = ModelPin.Set(model, fallback, ttl);
    if (!ok) { state["error"] = message; state["ok"] = false; return Results.Json(state, statusCode: 400); }
    state["ok"] = true;
    state["message"] = message;
    return Results.Json(state);
});

app.MapDelete("/admin/model", (HttpContext ctx) =>
{
    if (!AdminOk(ctx)) return Results.Json(AdminDenied(), statusCode: 503);
    var (ok, message, state) = ModelPin.Clear();
    state["ok"] = ok;
    state["message"] = message;
    return Results.Json(state);
});

// ADMIN_TOKEN gates every mutating admin call. Unset means the endpoints
// refuse rather than default open -- repointing all LLM traffic is a
// privilege, and the token is one line in .env.
static bool AdminOk(HttpContext ctx)
{
    if (string.IsNullOrEmpty(Env.AdminToken)) return false;
    var supplied = ctx.Request.Headers.Authorization.ToString();
    if (!supplied.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase)) return false;
    return supplied["Bearer ".Length..].Trim() == Env.AdminToken;
}

static JsonObject AdminDenied() => new()
{
    ["error"] = "admin endpoints require ADMIN_TOKEN to be set in /opt/llm-gateway/.env",
    ["hint"] = "add ADMIN_TOKEN=<anything> and restart llm-gateway, then send: Authorization: Bearer <token>",
};

// ---------------- chat sessions (cookie-keyed, v1.7.0) ----------------
app.MapGet("/v1/session", (HttpContext ctx) =>
{
    var sid = ctx.Request.Cookies[Env.SessionCookie];
    if (string.IsNullOrEmpty(sid))
    {
        sid = Guid.NewGuid().ToString("N");
        var data = new JsonObject { ["id"] = sid, ["messages"] = new JsonArray(), ["model"] = "auto", ["new"] = true };
        ctx.Response.Cookies.Append(Env.SessionCookie, sid, new CookieOptions
        {
            MaxAge = TimeSpan.FromDays(Env.SessionTtlDays),
            HttpOnly = true,
            SameSite = SameSiteMode.Lax,
            Path = "/",
        });
        return Results.Json(data);
    }
    var loaded = Sessions.Load(sid);
    var (messages, model, served) = loaded is { } t
        ? (t.Messages ?? new JsonArray(), t.Model, t.Served)
        : (new JsonArray(), "auto", (string?)null);
    return Results.Json(new JsonObject
    {
        ["id"] = sid,
        ["messages"] = messages,
        ["model"] = model,
        ["served"] = served,
        ["new"] = false,
    });
});

app.MapPost("/v1/session/clear", (HttpContext ctx) =>
{
    var sid = ctx.Request.Cookies[Env.SessionCookie];
    if (!string.IsNullOrEmpty(sid)) Sessions.Delete(sid);
    return Results.Json(new JsonObject { ["ok"] = true });
});

// ---------------- /v1/models ----------------
app.MapGet("/v1/models", async () =>
{
    // NOTE: 'auto-vision' is intentionally NOT advertised — clients send images
    // to 'auto' and the serving path upgrades them to the vision route
    // transparently. The alias still resolves for anyone who uses it.
    var ids = new List<string> { "auto", "free" };
    foreach (var p in Providers.All)
    {
        var served = await Providers.ProviderModelsAsync(p.Key);
        if (served is null) served = new HashSet<string> { Env.AutoModel }; // can't verify -> advertise default only
        foreach (var mid in served.OrderBy(x => x, StringComparer.Ordinal))
        {
            // Chat-capable models only. The ALI catalog mixes in audio TTS/ASR,
            // image/video generators and routers that cannot chat or call
            // tools; advertising them invites a client to select a dead end.
            var lm = mid.ToLowerInvariant();
            if (p.Key == "ali" && (lm == "auto" || lm.Contains("audio") || lm.Contains("tts")
                || lm.Contains("asr") || lm.Contains("image") || lm.Contains("video")
                || lm.Contains("decision") || lm.Contains("happywan")))
                continue;
            ids.Add($"{p.Label}-{mid}");
        }
    }
    // de-dup preserving order
    var seen = new HashSet<string>();
    var data = new JsonArray();
    foreach (var mid in ids)
    {
        if (!seen.Add(mid)) continue;
        data.Add(new JsonObject
        {
            ["id"] = mid,
            ["object"] = "model",
            ["created"] = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
            ["owned_by"] = "llm-gateway",
        });
    }
    return Results.Json(new JsonObject { ["object"] = "list", ["data"] = data });
});

// ---------------- chat + responses ----------------
app.MapPost("/v1/chat/completions", Chat.ChatCompletions);
app.MapPost("/v1/responses", Chat.Responses);

app.Run();

/// <summary>Best-effort snapshot of llama-ctrl /status (cached 5s; null = unreachable).</summary>
sealed class LocalStatusCache
{
    static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(3) };
    JsonNode? _cache;
    DateTime _at;

    public JsonObject Get()
    {
        var now = DateTime.UtcNow;
        if (_cache is null || now - _at > TimeSpan.FromSeconds(5))
        {
            try
            {
                using var resp = Http.GetAsync($"{Env.LocalCtrlUrl}/status").GetAwaiter().GetResult();
                resp.EnsureSuccessStatusCode();
                _cache = JsonNode.Parse(resp.Content.ReadAsStringAsync().GetAwaiter().GetResult());
            }
            catch { _cache = null; }
            _at = now;
        }
        if (_cache is null)
            return new JsonObject { ["reachable"] = false, ["detail"] = "ctrl unreachable" };
        var obj = (_cache as JsonObject)?.DeepClone() as JsonObject ?? new JsonObject();
        obj["reachable"] = true;
        return obj;
    }
}
