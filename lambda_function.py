import base64
import json

from predict import predict_provider


def response(status_code, body):
    return {
        'statusCode': status_code,
        'headers': {'Content-Type': 'application/json'},
        'body': json.dumps(body),
    }


def lambda_handler(event, context):
    try:
        payload = event
        if isinstance(event.get('body'), str):
            body = event['body']
            if event.get('isBase64Encoded'):
                body = base64.b64decode(body)
            payload = json.loads(body)
        return response(200, predict_provider(payload))
    except (ValueError, TypeError, OverflowError) as exc:
        return response(400, {'error': str(exc)})
