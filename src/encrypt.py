import struct
import os
from src.logger import logger
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import padding

def load_credentials_from_binary(filepath):
    """
    바이너리 파일에서 암호화 키 값과 IV 값을 읽어옵니다.
    (저장된 순서대로 KEY, IV를 읽어옵니다)

    Args:
        filepath (str): 읽어올 바이너리 파일 경로

    Returns:
        tuple: (key_value, iv_value) 또는 오류 발생 시 (None, None)
    """
    try:
        with open(filepath, 'rb') as f:
            # ENCRYPT_KEY 값 읽기
            key_len_bytes = f.read(4)
            if not key_len_bytes:
                raise ValueError("Can't read KEY length (File is too short).")
            key_len = struct.unpack('>I', key_len_bytes)[0]
            key_bytes = f.read(key_len)
            if len(key_bytes) != key_len:
                raise ValueError("Can't read KEY compeltely.")
            key_value = key_bytes.decode('utf-8')

            # ENCRYPT_IV 값 읽기
            iv_len_bytes = f.read(4)
            if not iv_len_bytes:
                raise ValueError("Can't read IV length (File is too short).")
            iv_len = struct.unpack('>I', iv_len_bytes)[0]
            iv_bytes = f.read(iv_len)
            if len(iv_bytes) != iv_len:
                raise ValueError("Can't read IV compeltely.")
            iv_value = iv_bytes.decode('utf-8')

            logger.debug(f"Success: '{filepath}' read KEY, IV from file")
            return key_value, iv_value
    except FileNotFoundError:
        logger.error(f"Error: File '{filepath}' Not Found.")
        return None, None
    except struct.error as e:
        logger.error(f"Error: Error occurred while unpacking data. File might be damaged. {e}")
        return None, None
    except ValueError as e:
        logger.error(f"Error: Error occurred while reading data. {e}")
        return None, None
    except IOError as e:
        logger.error(f"Error: Error occurred while reading data. {e}")
        return None, None
    except Exception as e:
        logger.error(f"Unknown Error: {e}")
        return None, None

def decrypt_file_aes256_cbc(input_filepath, output_filepath, key_str, iv_str):
    """AES-256 CBC 방식으로 파일을 복호화합니다."""
    try:
        key = key_str.encode('utf-8')
        iv = iv_str.encode('utf-8')

        if len(key) != 32:
            raise ValueError(f"Key must be 32 Byte. length: {len(key)}Byte")
        if len(iv) != 16:
            raise ValueError(f"IV must be 16 Byte. length: {len(iv)}Byte")

        cipher = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
        decryptor = cipher.decryptor()
        unpadder = padding.PKCS7(algorithms.AES.block_size).unpadder()

        with open(input_filepath, 'rb') as infile, open(output_filepath, 'wb') as outfile:
            while True:
                encrypted_chunk = infile.read(4096)  # 암호화된 파일을 4KB씩 읽습니다.
                if not encrypted_chunk:
                    break  # 파일의 끝

                decrypted_data = decryptor.update(encrypted_chunk)
                unpadded_data = unpadder.update(decrypted_data)
                outfile.write(unpadded_data)

            # 모든 청크 처리 후 마지막 복호화 및 언패딩 처리
            final_decrypted_block = decryptor.finalize()
            final_unpadded_data = unpadder.update(final_decrypted_block) + unpadder.finalize()
            outfile.write(final_unpadded_data)

        logger.debug(f"File '{input_filepath}' Successfully decrypted and saved at '{output_filepath}'.")
    except ValueError as ve:
        # 패딩 오류 등은 ValueError로 발생할 수 있습니다.
        logger.error(f"Decrypt Error (Wrong KEY, IV, damaged file or padding error): {ve}")
        if os.path.exists(output_filepath):
            try:
                os.remove(output_filepath)
                logger.debug(f"partial writed decrypted file '{output_filepath}' deleted.")
            except OSError as oe:
                logger.error(f"partial writed decrypted file '{output_filepath}' failed to delete. {oe}.")
    except Exception as e:
        print(f"other decrypt error: {e}")
        if os.path.exists(output_filepath):
            try:
                os.remove(output_filepath)
                logger.debug(f"partial writed decrypted file '{output_filepath}' deleted.")
            except OSError as oe:
                logger.error(f"partial writed decrypted file '{output_filepath}' failed to delete. {oe}.")