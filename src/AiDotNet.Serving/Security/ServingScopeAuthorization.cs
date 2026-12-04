using AiDotNet.Serving.Configuration;
using Microsoft.AspNetCore.Authorization;
using Microsoft.Extensions.Options;

namespace AiDotNet.Serving.Security;

/// <summary>
/// Requires the caller to hold one API scope.
/// </summary>
internal sealed class ServingScopeRequirement : IAuthorizationRequirement
{
    public ServingScopeRequirement(ApiKeyScopes scope)
    {
        Scope = scope;
    }

    public ApiKeyScopes Scope { get; }
}

/// <summary>
/// Evaluates <see cref="ServingScopeRequirement"/> through
/// <see cref="ServingCallerClaims"/>.
/// </summary>
internal sealed class ServingScopeAuthorizationHandler : AuthorizationHandler<ServingScopeRequirement>
{
    private readonly IOptions<ServingSecurityOptions> _security;
    private readonly ITierResolver _tierResolver;
    private readonly IHttpContextAccessor _httpContextAccessor;

    public ServingScopeAuthorizationHandler(
        IOptions<ServingSecurityOptions> security,
        ITierResolver tierResolver,
        IHttpContextAccessor httpContextAccessor)
    {
        _security = security;
        _tierResolver = tierResolver;
        _httpContextAccessor = httpContextAccessor;
    }

    protected override Task HandleRequirementAsync(AuthorizationHandlerContext context, ServingScopeRequirement requirement)
    {
        var httpContext = context.Resource as HttpContext ?? _httpContextAccessor.HttpContext;
        if (httpContext != null &&
            ServingCallerClaims.HasScope(
                context.User,
                requirement.Scope,
                _security.Value.Admin,
                () => _tierResolver.ResolveTier(httpContext)))
        {
            context.Succeed(requirement);
        }

        return Task.CompletedTask;
    }
}
