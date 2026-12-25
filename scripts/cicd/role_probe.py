"""Read-only HTTP checks, executed inside a serving pod. Never print credentials."""
import json
import time


class ProbeFailure(RuntimeError):
    def __init__(self,endpoint,status):
        self.endpoint,self.status=endpoint,status
        super().__init__('Read-only HTTP verification failed')


def probe_token(user):
    """Admin token that both the serving API and the staged candidate accept.

    The probe runs in the active pod, which can be older than the cohort it
    calls (api-preview). APIs that check session fingerprints refuse a token
    without the "sv" claim, so always add it. An older image has no
    session_fingerprint, so derive the same HMAC here. APIs from before
    fingerprints ignore the extra claim.
    """
    import hashlib
    import hmac
    from backend.app.core import security
    from backend.app.core.config import get_settings
    secret = get_settings().auth_secret_key.encode('utf-8')
    fingerprint = getattr(security, 'session_fingerprint', None)
    if fingerprint is not None:
        sv = fingerprint(user)
    else:
        material = f"{user.id}|{user.password_hash}|{getattr(user.role, 'value', user.role)}|{bool(user.is_active)}"
        sv = security._base64url_encode(hmac.new(secret, material.encode('utf-8'), hashlib.sha256).digest()[:16])
    header, payload, _ = security.create_access_token(user.id, user.role.value).split('.')
    claims = json.loads(security._base64url_decode(payload))
    claims['sv'] = sv
    signing_input = header + '.' + security._base64url_encode(json.dumps(claims, separators=(',', ':')).encode('utf-8'))
    signature = hmac.new(secret, signing_input.encode('ascii'), hashlib.sha256).digest()
    return signing_input + '.' + security._base64url_encode(signature)


def check(base, *, light=False, patience=None):
    import requests
    from sqlalchemy import select
    from backend.app.db.models import User, UserRole, Region
    from backend.app.db.session import SessionLocal
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.is_active.is_(True), User.role == UserRole.ADMIN))
        if user is None:
            raise RuntimeError('A read-only administrator probe identity is unavailable')
        token = probe_token(user)
        regions = list(db.scalars(select(Region).where(Region.is_active.is_(True), Region.active_model_version_id.is_not(None))))
        paths = ['/admin/regions', '/admin/training-monitor/capabilities']
        for region in regions:
            key = str(region.id)
            paths.append('/regions/'+key+'/prediction-window')
            if not light:
                paths.extend(['/regions/'+key+'/forecast-dashboard', '/admin/regions/'+key+'/model-quality?hours=24',
                              '/admin/regions/'+key+'/feature-importance'])
    durations = []
    with requests.Session() as client:
        client.trust_env = False
        client.headers['Authorization'] = 'Bearer ' + token
        client.headers['ngrok-skip-browser-warning'] = 'true'
        for path in paths:
            started = time.monotonic()
            response = client.get(base.rstrip('/') + path, timeout=(3, patience or (10 if light else 90)))
            if response.status_code != 200:
                label=path.rsplit('/',1)[-1].split('?',1)[0]
                if path=='/admin/regions':label='regions'
                raise ProbeFailure(label,response.status_code)
            response.json()
            durations.append(round(time.monotonic()-started, 3))
    return {'read_only': True, 'requests':len(paths), 'active_regions':len(regions),
            'max_seconds':max(durations, default=0), 'errors':0}


def run_check(base, *, light=False, patience=None):
    """Keep exec successful so the controller receives sanitized failure facts."""
    try:
        return check(base,light=light,patience=patience)
    except Exception as error:
        result={'probe_failed':True,'errors':1,'error_type':type(error).__name__}
        if isinstance(error,ProbeFailure):
            result.update(endpoint=error.endpoint,http_status=error.status)
        return result


if __name__ == '__main__':
    import sys
    print(json.dumps(check(sys.argv[1])))
