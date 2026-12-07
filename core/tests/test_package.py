from recon3d import environment_status


def test_environment_status_is_package_metadata_only():
    assert environment_status() == {
        "package": "recon3d",
        "version": "0.1.0",
        "status": "ambiente configurado",
    }
