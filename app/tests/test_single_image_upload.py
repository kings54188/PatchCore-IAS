"""File uploads are one still image, so frame selection must be explicit."""
import io

from PIL import Image

from test_system_api import client  # noqa: F401


def test_animated_png_rejected_without_record(client):
    first = Image.new('RGB', (256, 256), 'white')
    second = Image.new('RGB', (256, 256), 'red')
    payload = io.BytesIO()
    first.save(payload, format='PNG', save_all=True, append_images=[second], duration=100)
    response = client.post('/api/detect', data={'category': 'grid'},
                           files={'image': ('animated.png', payload.getvalue(), 'image/png')})
    assert response.status_code == 422
    assert '单帧' in response.json()['detail']
    assert client.get('/api/history').json()['items'] == []
