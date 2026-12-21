"use strict";

const MODEL_DATABASE = "enen-models";
const MODEL_STORE = "validated-models";
const MODEL_KEY = "last";
const MODEL_RECORD_VERSION = 2;
const MODEL_MAGIC = 0x4e454e45;
const MODEL_FORMAT_VERSION = 1;
const MODEL_LAYER_COUNT = 4;
const MODEL_STORAGE_TIMEOUT_MS = 5000;

function openModelDatabase() {
  return new Promise((resolve, reject) => {
    if (!window.indexedDB) {
      reject(new Error("IndexedDB is unavailable"));
      return;
    }
    const request = window.indexedDB.open(MODEL_DATABASE, 1);
    let settled = false;
    const timeout = setTimeout(() => {
      if (settled) return;
      settled = true;
      try {
        request.transaction?.abort();
      } catch {
        // The open or upgrade request may already have ended.
      }
      reject(new Error("Browser model storage did not respond within 5 seconds"));
    }, MODEL_STORAGE_TIMEOUT_MS);
    request.onupgradeneeded = () => {
      const database = request.result;
      if (!database.objectStoreNames.contains(MODEL_STORE)) {
        database.createObjectStore(MODEL_STORE);
      }
    };
    request.onsuccess = () => {
      if (settled) {
        request.result.close();
        return;
      }
      settled = true;
      clearTimeout(timeout);
      resolve(request.result);
    };
    request.onerror = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      reject(request.error || new Error("Could not open model storage"));
    };
    request.onblocked = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      reject(new Error("Browser model storage is open in an incompatible tab"));
    };
  });
}

async function modelStorageOperation(mode, action) {
  const database = await openModelDatabase();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = database.transaction(MODEL_STORE, mode);
      const store = transaction.objectStore(MODEL_STORE);
      let request;
      let settled = false;
      const timeout = setTimeout(() => {
        if (settled) return;
        settled = true;
        try {
          transaction.abort();
        } catch {
          // Completion won the race; its handler will settle the operation.
        }
        reject(new Error("Browser model storage did not respond within 5 seconds"));
      }, MODEL_STORAGE_TIMEOUT_MS);
      const fail = (error) => {
        if (settled) return;
        settled = true;
        clearTimeout(timeout);
        reject(error);
      };
      try {
        request = action(store);
      } catch (error) {
        try {
          transaction.abort();
        } catch {
          // The transaction may already have ended after a synchronous error.
        }
        fail(error);
        return;
      }
      transaction.oncomplete = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timeout);
        resolve(request?.result);
      };
      transaction.onerror = () => fail(
        transaction.error || request?.error || new Error("Model storage failed"),
      );
      transaction.onabort = () => fail(
        transaction.error || new Error("Model storage was aborted"),
      );
    });
  } finally {
    database.close();
  }
}

function readStoredModel() {
  return modelStorageOperation("readonly", (store) => store.get(MODEL_KEY));
}

function writeStoredModel(record) {
  return modelStorageOperation("readwrite", (store) => store.put(record, MODEL_KEY));
}

async function deleteStoredModelRevision(revision) {
  const database = await openModelDatabase();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = database.transaction(MODEL_STORE, "readwrite");
      const store = transaction.objectStore(MODEL_STORE);
      let removed = false;
      let settled = false;
      const timeout = setTimeout(() => {
        if (settled) return;
        settled = true;
        try {
          transaction.abort();
        } catch {
          // Completion won the race; its handler will settle the operation.
        }
        reject(new Error("Browser model storage did not respond within 5 seconds"));
      }, MODEL_STORAGE_TIMEOUT_MS);
      const request = store.get(MODEL_KEY);
      request.onsuccess = () => {
        if (request.result?.revision === revision) {
          store.delete(MODEL_KEY);
          removed = true;
        }
      };
      transaction.oncomplete = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timeout);
        resolve(removed);
      };
      const fail = (error) => {
        if (settled) return;
        settled = true;
        clearTimeout(timeout);
        reject(error);
      };
      transaction.onerror = () => fail(
        transaction.error || new Error("Model storage failed"),
      );
      transaction.onabort = () => fail(
        transaction.error || new Error("Model storage was aborted"),
      );
    });
  } finally {
    database.close();
  }
}

function serializedModelShape(model) {
  if (!(model instanceof ArrayBuffer) || model.byteLength < 28 ||
      model.byteLength > 1_000_000) {
    return null;
  }
  const view = new DataView(model);
  if (view.getUint32(0, true) !== MODEL_MAGIC ||
      view.getUint32(4, true) !== MODEL_FORMAT_VERSION ||
      view.getUint32(8, true) !== MODEL_LAYER_COUNT) {
    return null;
  }
  const shape = Array.from(
    { length: MODEL_LAYER_COUNT },
    (_, layer) => view.getInt32(12 + layer * 4, true),
  );
  if (shape[0] !== 64 || shape[3] !== 10 ||
      shape[1] < 4 || shape[1] > 256 ||
      shape[2] < 4 || shape[2] > 256) {
    return null;
  }
  let parameterCount = 0;
  for (let layer = 0; layer < shape.length - 1; layer += 1) {
    parameterCount += shape[layer] * shape[layer + 1] + shape[layer + 1];
  }
  const expectedBytes = 12 + MODEL_LAYER_COUNT * 4 + parameterCount * 8;
  return expectedBytes === model.byteLength ? shape : null;
}

function validStoredRecord(record) {
  if (!record || record.version !== MODEL_RECORD_VERSION ||
      typeof record.revision !== "string" || record.revision.length < 8 ||
      !record.config) {
    return false;
  }
  const { firstHidden, secondHidden, epochs, learningRate } = record.config;
  const shape = serializedModelShape(record.model);
  return shape !== null && shape[1] === firstHidden && shape[2] === secondHidden &&
    Number.isInteger(firstHidden) && firstHidden >= 4 && firstHidden <= 256 &&
    Number.isInteger(secondHidden) && secondHidden >= 4 && secondHidden <= 256 &&
    Number.isInteger(epochs) && epochs >= 10 && epochs <= 100 &&
    [0.03, 0.05, 0.08].includes(learningRate);
}
