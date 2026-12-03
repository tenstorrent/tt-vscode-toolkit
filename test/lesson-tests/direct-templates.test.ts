/**
 * Direct API templates: runs the hardware-free Python tests in test/python.
 *
 * The Python file pulls decode_step / open_mesh / close_mesh out of each template and
 * checks them against fake Generators and a fake ttnn. See the docstring in
 * test/python/test_direct_templates.py for what it does and does not cover.
 */
import { expect } from 'chai';
import { execFile } from 'child_process';
import { promisify } from 'util';
import * as path from 'path';

const execFileAsync = promisify(execFile);

describe('Direct API templates (Python unit tests)', () => {
  it('pass python3 -m unittest on test/python', async function () {
    this.timeout(30000);
    const root = path.join(__dirname, '../..');
    try {
      // -I: isolated mode, so nothing in the working directory shadows the stdlib.
      await execFileAsync('python3', ['-I', '-m', 'unittest', 'discover', '-s', 'test/python'], { cwd: root });
    } catch (err: any) {
      // unittest writes its report to stderr
      expect.fail(`Python tests failed:\n${err.stderr || err.message}`);
    }
  });
});
